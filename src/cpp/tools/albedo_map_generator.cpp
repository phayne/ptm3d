/**
 * @file albedo_map_generator.cpp
 * @brief Per-facet albedo files for icosphere meshes, sampled from a global
 *        albedo map in FITS format.
 *
 * For each mesh resolution N from min_res to max_res, the albedo at every facet
 * center is interpolated bilinearly from the map. Facets left without a value
 * take that of the nearest facet with one, and values outside [0.01, 0.99] are
 * replaced by a weighted mean of nearby facets. The result is written as
 * <Body>_Albedo_res<N>.bin, the file the thermal engine reads for that mesh
 * resolution.
 */
#include "../mesh/mesh_utils.h"
#include "../maps/spatial_map.h"
#include "../constants/constants.h"
#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <filesystem>
#include <atomic>
#include <mutex>
#include <cmath>
#include <fitsio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace ptm;

namespace {
    // Albedos outside [MIN_REASONABLE_ALBEDO, MAX_REASONABLE_ALBEDO] are replaced
    // by fixOutOfRangeAlbedos()
    constexpr double MIN_REASONABLE_ALBEDO = 0.01;
    constexpr double MAX_REASONABLE_ALBEDO = 0.99;
    // Initial value of every facet, and the marker of a facet with no map
    // value yet. A map value equal to it is also treated as missing.
    constexpr double DEFAULT_ALBEDO = 0.5;
}

/**
 * @brief Longitude margin for a mesh of a given resolution [deg].
 *
 * 2.5 times 360/(5 4^N), limited to 0.5-5 deg. Not called in this program.
 *
 * @param resolution Icosphere subdivision level N
 */
double calculateLongitudeBuffer(int resolution) {
    double base_triangle_size = 360.0 / (std::pow(4, resolution) * 5);
    double buffer = std::min(5.0, std::max(0.5, base_triangle_size * 2.5));

    return buffer;
}

/**
 * @brief Draw a text progress bar on the current line of standard output.
 * @param current  Items done
 * @param total    Items in all
 * @param barWidth Bar width in characters
 */
void printProgressBar(size_t current, size_t total, int barWidth = 50) {
    float progress = static_cast<float>(current) / total;
    int pos = static_cast<int>(barWidth * progress);
    
    std::cout << "\r[";
    for (int i = 0; i < barWidth; ++i) {
        if (i < pos) std::cout << "=";
        else if (i == pos) std::cout << ">";
        else std::cout << " ";
    }
    
    std::cout << "] " << int(progress * 100.0) << "% (" << current << "/" << total << ")" << std::flush;
}

void fixOutOfRangeAlbedos(std::vector<double>& face_albedos, const std::shared_ptr<Mesh>& mesh);
void exportAlbedoMapToFile(const std::string& filename, const std::vector<double>& albedos);
std::vector<double> importAlbedoMapFromFile(const std::string& filename);


/**
 * @brief Basic checks that a file is FITS before CFITSIO opens it.
 *
 * The file must exist, be at least one 2880-byte FITS block long, and begin
 * with the SIMPLE keyword.
 *
 * @param filename Path of the FITS file
 * @return True if all checks pass.
 */
bool validateFITSFile(const std::string& filename) {
    std::cout << "Validating FITS file: " << filename << std::endl;
    
    // Check if file exists and is readable
    if (!std::filesystem::exists(filename)) {
        std::cerr << "Error: FITS file does not exist: " << filename << std::endl;
        return false;
    }
    
    std::ifstream testFile(filename, std::ios::binary);
    if (!testFile) {
        std::cerr << "Error: Cannot open FITS file: " << filename << std::endl;
        return false;
    }
    
    // A FITS file holds at least one 2880-byte block
    testFile.seekg(0, std::ios::end);
    std::streamsize fileSize = testFile.tellg();
    if (fileSize < 2880) {
        std::cerr << "Error: FITS file too small, possibly corrupted: " << filename << std::endl;
        return false;
    }
    
    // Check FITS header signature
    testFile.seekg(0, std::ios::beg);
    char header[80];
    testFile.read(header, 80);
    if (strncmp(header, "SIMPLE  =", 9) != 0) {
        std::cerr << "Error: Invalid FITS header (missing SIMPLE keyword)" << std::endl;
        return false;
    }
    
    std::cout << "FITS file validation passed. File size: " << fileSize << " bytes" << std::endl;
    return true;
}

/**
 * @brief Read a 2-D FITS image into a SpatialMap with CFITSIO, without FITSReader.
 *
 * The fallback when SpatialMap::loadFromFITS fails. The bounds follow from the
 * linear WCS keywords as in FITSReader::readWCS: lon_min = CRVAL1 -
 * (CRPIX1 - 1) CDELT1 and lon_max = lon_min + NAXIS1 CDELT1, likewise for
 * latitude. A missing keyword defaults on its own: CRPIX to the image center,
 * CRVAL to 0, CDELT to 1 deg. NaN pixels are set to 0.
 *
 * @param map      Map to fill
 * @param filename Path of the FITS file
 * @return True on success.
 */
bool directLoadFITSToSpatialMap(SpatialMap& map, const std::string& filename) {
    fitsfile* fptr = nullptr;
    int status = 0;
    
    // Open the FITS file
    fits_open_file(&fptr, filename.c_str(), READONLY, &status);
    if (status) {
        char error_msg[80];
        fits_get_errstatus(status, error_msg);
        std::cerr << "CFITSIO Error opening file: " << error_msg << std::endl;
        return false;
    }
    
    // Get image dimensions
    long naxes[2] = {0, 0};
    int naxis = 0;
    fits_get_img_dim(fptr, &naxis, &status);
    fits_get_img_size(fptr, 2, naxes, &status);
    
    if (status || naxis != 2) {
        std::cerr << "Error: Failed to get image dimensions" << std::endl;
        fits_close_file(fptr, &status);
        return false;
    }
    
    long width = naxes[0];
    long height = naxes[1];
    
    std::cout << "FITS dimensions: " << width << "x" << height << std::endl;
    
    // Read WCS information for coordinate mapping
    double crpix1 = 0, crpix2 = 0;  // Reference pixel
    double crval1 = 0, crval2 = 0;  // Value at reference pixel
    double cdelt1 = 0, cdelt2 = 0;  // Pixel size/increment
    
    // WCS keywords, each with its own default when absent
    fits_read_key(fptr, TDOUBLE, "CRPIX1", &crpix1, nullptr, &status);
    if (status) {
        status = 0;
        crpix1 = width / 2.0;  // Default to center pixel
    }
    
    fits_read_key(fptr, TDOUBLE, "CRPIX2", &crpix2, nullptr, &status);
    if (status) {
        status = 0;
        crpix2 = height / 2.0;  // Default to center pixel
    }
    
    fits_read_key(fptr, TDOUBLE, "CRVAL1", &crval1, nullptr, &status);
    if (status) {
        status = 0;
        crval1 = 0.0;  // Default to 0 longitude at center
    }
    
    fits_read_key(fptr, TDOUBLE, "CRVAL2", &crval2, nullptr, &status);
    if (status) {
        status = 0;
        crval2 = 0.0;  // Default to 0 latitude at center
    }
    
    fits_read_key(fptr, TDOUBLE, "CDELT1", &cdelt1, nullptr, &status);
    if (status) {
        status = 0;
        cdelt1 = 1.0;  // Default to 1 degree per pixel
    }
    
    fits_read_key(fptr, TDOUBLE, "CDELT2", &cdelt2, nullptr, &status);
    if (status) {
        status = 0;
        cdelt2 = 1.0;  // Default to 1 degree per pixel
    }
    
    // Bounds as FITSReader::readWCS computes them
    double lon_min = crval1 - (crpix1 - 1) * cdelt1;
    double lon_max = lon_min + width * cdelt1;
    double lat_min = crval2 - (crpix2 - 1) * cdelt2;
    double lat_max = lat_min + height * cdelt2;
    
    std::cout << "Coordinate ranges from FITS:" << std::endl;
    std::cout << "  Longitude: " << lon_min << " to " << lon_max << " degrees" << std::endl;
    std::cout << "  Latitude: " << lat_min << " to " << lat_max << " degrees" << std::endl;
    
    // Allocate memory for image data
    std::vector<float> image_data(width * height);
    
    // Read the image data
    long fpixel[2] = {1, 1};  // FITS uses 1-based indexing
    int anynul = 0;
    float nullval = 0;
    
    // Try to read as float first
    status = 0;
    fits_read_pix(fptr, TFLOAT, fpixel, width * height, &nullval,
                  image_data.data(), &anynul, &status);
                  
    if (status) {
        status = 0;
        std::cout << "Float read failed, trying as double..." << std::endl;
        
        // Try reading as double if float read fails
        std::vector<double> double_data(width * height);
        fits_read_pix(fptr, TDOUBLE, fpixel, width * height, &nullval,
                      double_data.data(), &anynul, &status);
                      
        if (status) {
            std::cerr << "Failed to read image data" << std::endl;
            fits_close_file(fptr, &status);
            return false;
        }
        
        // Convert double to float
        for (size_t i = 0; i < double_data.size(); i++) {
            image_data[i] = static_cast<float>(double_data[i]);
        }
    }
    
    // Close the FITS file
    fits_close_file(fptr, &status);
    
    // Check for NaN or invalid values and calculate statistics
    float min_val = std::numeric_limits<float>::max();
    float max_val = -std::numeric_limits<float>::max();
    int nan_count = 0;
    
    for (size_t i = 0; i < image_data.size(); i++) {
        if (std::isnan(image_data[i])) {
            image_data[i] = 0.0f;  // Replace NaN with 0
            nan_count++;
        } else {
            min_val = std::min(min_val, image_data[i]);
            max_val = std::max(max_val, image_data[i]);
        }
    }
    
    if (nan_count > 0) {
        std::cout << "Warning: Replaced " << nan_count << " NaN values with 0" << std::endl;
    }
    
    std::cout << "Data range: " << min_val << " to " << max_val << std::endl;
    
    // Fill the SpatialMap from the pixel array
    bool success = map.initializeFromData(
        image_data.data(), 
        width, 
        height, 
        lon_min, 
        lon_max, 
        lat_min, 
        lat_max
    );
    
    if (!success) {
        std::cerr << "Failed to initialize SpatialMap with loaded data" << std::endl;
        return false;
    }
    
    std::cout << "Successfully loaded FITS data directly into SpatialMap" << std::endl;
    return true;
}

/**
 * @brief Check the FITS structure with CFITSIO, then load it with
 *        SpatialMap::loadFromFITS.
 *
 * The primary HDU must be a 2-D image. Exceptions are caught and reported.
 *
 * @param map      Map to fill
 * @param filename Path of the FITS file
 * @return True if the map loaded with positive dimensions.
 */
bool safelyLoadFITSFile(SpatialMap& map, const std::string& filename) {
    try {
        // First validate the file
        if (!validateFITSFile(filename)) {
            return false;
        }
        
        std::cout << "Attempting to load FITS file..." << std::endl;
        
        // 1. Open with CFITSIO
        fitsfile* fptr = nullptr;
        int status = 0;
        
        std::cout << "Opening FITS file with CFITSIO..." << std::endl;
        fits_open_file(&fptr, filename.c_str(), READONLY, &status);
        
        if (status) {
            char error_msg[80];
            fits_get_errstatus(status, error_msg);
            std::cerr << "CFITSIO Error: " << error_msg << std::endl;
            return false;
        }
        
        // 2. Count the HDUs
        int num_hdus = 0;
        fits_get_num_hdus(fptr, &num_hdus, &status);
        
        if (status) {
            char error_msg[80];
            fits_get_errstatus(status, error_msg);
            std::cerr << "CFITSIO Error getting HDU count: " << error_msg << std::endl;
            fits_close_file(fptr, &status);
            return false;
        }
        
        std::cout << "FITS file has " << num_hdus << " HDUs" << std::endl;
        
        // 3. Move to the primary HDU
        int hdu_type = 0;
        fits_movabs_hdu(fptr, 1, &hdu_type, &status);
        
        if (status) {
            char error_msg[80];
            fits_get_errstatus(status, error_msg);
            std::cerr << "CFITSIO Error moving to primary HDU: " << error_msg << std::endl;
            fits_close_file(fptr, &status);
            return false;
        }
        
        // 4. It must be an image
        if (hdu_type != IMAGE_HDU) {
            std::cerr << "Error: Primary HDU is not an image (" << hdu_type << ")" << std::endl;
            fits_close_file(fptr, &status);
            return false;
        }
        
        // 5. It must be two-dimensional
        int num_dims = 0;
        fits_get_img_dim(fptr, &num_dims, &status);
        
        if (status || num_dims != 2) {
            std::cerr << "Error: FITS image is not 2D (dimensions: " << num_dims << ")" << std::endl;
            fits_close_file(fptr, &status);
            return false;
        }
        
        long dims[2] = {0, 0};
        fits_get_img_size(fptr, 2, dims, &status);
        
        if (status) {
            char error_msg[80];
            fits_get_errstatus(status, error_msg);
            std::cerr << "CFITSIO Error getting image size: " << error_msg << std::endl;
            fits_close_file(fptr, &status);
            return false;
        }
        
        std::cout << "FITS image dimensions: " << dims[0] << "x" << dims[1] << std::endl;
        
        fits_close_file(fptr, &status);
        
        // 6. Load through SpatialMap
        std::cout << "Validated FITS structure, now loading into SpatialMap..." << std::endl;
        
        bool result = map.loadFromFITS(filename);
        
        if (!result) {
            std::cerr << "Failed to load FITS file: " << map.getLastError() << std::endl;
            return false;
        }
        
        if (map.getWidth() <= 0 || map.getHeight() <= 0) {
            std::cerr << "Error: Loaded map has invalid dimensions: " 
                      << map.getWidth() << "x" << map.getHeight() << std::endl;
            return false;
        }
        
        return true;
    }
    catch (const std::exception& e) {
        std::cerr << "Exception during FITS loading: " << e.what() << std::endl;
        return false;
    }
    catch (...) {
        std::cerr << "Unknown exception during FITS loading" << std::endl;
        return false;
    }
}

/**
 * @brief Write per-facet albedo files for a range of icosphere resolutions.
 *
 * Usage: albedo_map_generator <albedo.fits> <output_dir> [min_res] [max_res],
 * with resolutions 3 to 7 by default. For each resolution:
 * (1) the map is interpolated bilinearly at each facet center, at the facet's
 * latitude (north positive) as every engine sampling path does, and values in
 * [0, 1] other than the map's missing value are kept,
 * (2) the same interpolation is repeated for facets still at DEFAULT_ALBEDO,
 * (3) facets still without a value take the value of the nearest facet that
 * has one, (4) fixOutOfRangeAlbedos() replaces values outside [0.01, 0.99],
 * (5) values are clamped to [0.01, 1], and values equal to the map's missing
 * value, NaN or outside [0, 1] are set to DEFAULT_ALBEDO.
 * The body name in the output file name is guessed from the input file name
 * (lunar or moon, mercury, europa, mars, enceladus, titan, ceres) and is
 * Europa otherwise.
 *
 * @return 0 on success, 1 on a usage error or when the map cannot be read.
 */
int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "Usage: " << argv[0] << " <high_res_albedo.fits> <output_dir> [min_res] [max_res]" << std::endl;
        std::cout << "  min_res: Minimum resolution level (default: 3)" << std::endl;
        std::cout << "  max_res: Maximum resolution level (default: 7)" << std::endl;
        return 1;
    }
    
    std::string input_map = argv[1];
    std::string output_dir = argv[2];
    int min_resolution = (argc > 3) ? std::stoi(argv[3]) : 3;
    int max_resolution = (argc > 4) ? std::stoi(argv[4]) : 7;
    
    std::filesystem::create_directories(output_dir);
    
    std::cout << "Loading high-resolution albedo map: " << input_map << std::endl;
    SpatialMap albedo_map;

    // SpatialMap::loadFromFITS first, then the direct CFITSIO reader
    if (!safelyLoadFITSFile(albedo_map, input_map)) {
        std::cout << "Standard FITS loading failed, trying direct approach..." << std::endl;
        if (!directLoadFITSToSpatialMap(albedo_map, input_map)) {
            std::cerr << "Fatal error: Could not load the albedo map. Exiting." << std::endl;
            return 1;
        }
    }

    if (albedo_map.getMin() < 0.0 || albedo_map.getMax() > 1.0) {
        std::cout << "Warning: Albedo values outside expected range [0,1]." << std::endl;
        std::cout << "Map range: " << albedo_map.getMin() << " to " << albedo_map.getMax() << std::endl;
        std::cout << "Values will be clamped during processing." << std::endl;
    }
    
    std::cout << "Loaded map: " << albedo_map.getWidth() << "x" << albedo_map.getHeight() << " pixels" << std::endl;
    std::cout << "Longitude range: " << albedo_map.getLonMin() << " to " << albedo_map.getLonMax() << " degrees" << std::endl;
    std::cout << "Latitude range: " << albedo_map.getLatMin() << " to " << albedo_map.getLatMax() << " degrees" << std::endl;
    std::cout << "Data range: " << albedo_map.getMin() << " to " << albedo_map.getMax() << std::endl;
    std::cout << "Map resolution: " << albedo_map.getWidth() << "x" << albedo_map.getHeight() << std::endl;
    std::cout << "Value range: " << albedo_map.getMin() << " to " << albedo_map.getMax() << std::endl;
    
    // Process each resolution level
    for (int resolution = min_resolution; resolution <= max_resolution; resolution++) {
        std::cout << "\nGenerating mesh for resolution " << resolution << "..." << std::endl;
        
        // Icosphere of 20 4^N facets, facet latitudes and longitudes in degrees
        MeshUtils mesh_utils;
        mesh_utils.setMeshResolution(resolution);
        auto mesh = mesh_utils.getMesh();
        
        size_t num_faces = mesh->faces.size();
        std::cout << "Mesh has " << num_faces << " faces" << std::endl;
        
        std::vector<double> face_albedos(num_faces, DEFAULT_ALBEDO);
        int direct_averaging_count = 0;
        
        // First pass: bilinear interpolation at each facet center. No average
        // over the facet area is taken.
        std::cout << "Performing triangle-based averaging..." << std::endl;
        
        std::atomic<size_t> completed(0);
        std::mutex progress_mutex;
        const size_t total_faces = mesh->faces.size();
        const size_t update_frequency = std::max(size_t(100), total_faces / 1000);
        
        #pragma omp parallel
        {
            #pragma omp single
            direct_averaging_count = 0;
            
            // Not used
            std::vector<double> local_face_albedos(num_faces, DEFAULT_ALBEDO);
            
            size_t num_faces = mesh->faces.size();
            int local_count = 0;
            
            #pragma omp for schedule(dynamic, 100) nowait
            for (size_t f = 0; f < num_faces; f++) {
                const auto& face = mesh->faces[f];
                
                // Skip facets with a vertex index out of range
                if (face[0] >= mesh->vertices.size() || 
                    face[1] >= mesh->vertices.size() || 
                    face[2] >= mesh->vertices.size()) {
                    continue;
                }
                
                double lat = mesh->latitudes[f];
                double lon = mesh->longitudes[f];
                
                // Longitude to [0, 360) [deg]
                while (lon < 0.0) {
                    lon += 360.0;
                }
                while (lon >= 360.0) {
                    lon -= 360.0;
                }
                
                // Bilinear interpolation, wrapping at 0/360 deg on a global map.
                // The latitude is north positive, as in every engine path that
                // samples the map (ptm_thermal_sim, thermal_model, albedo_manager).
                double map_albedo = albedo_map.getValue(lon, lat);
                
                // Keep values in [0, 1] that are not the map's missing value
                if (map_albedo != albedo_map.getMissingValue() && 
                    map_albedo >= 0.0 && map_albedo <= 1.0) {
                    face_albedos[f] = map_albedo;
                    local_count++;
                }
                
                size_t current = ++completed;
                if (current % update_frequency == 0 || current == total_faces) {
                    std::lock_guard<std::mutex> lock(progress_mutex);
                    printProgressBar(current, total_faces);
                }
            }
            
            #pragma omp atomic
            direct_averaging_count += local_count;
        }
        
        std::cout << std::endl;
        
        std::cout << "Triangle-based averaging found valid albedos for " << direct_averaging_count 
                  << " of " << num_faces << " faces ("
                  << (100.0 * direct_averaging_count / num_faces) << "%)" << std::endl;
        
        // Second pass: the same interpolation for facets still at DEFAULT_ALBEDO.
        // It gives the same result as the first pass, so it adds a value only
        // where the first pass skipped the facet.
        if (direct_averaging_count < num_faces) {
            int interpolation_count = 0;
            
            std::cout << "Performing bilinear interpolation at face centers..." << std::endl;
            for (size_t f = 0; f < num_faces; f++) {
                if (face_albedos[f] == DEFAULT_ALBEDO) {
                    double lat = mesh->latitudes[f];
                    double lon = mesh->longitudes[f];

                    while (lon < 0) lon += 360.0;
                    while (lon >= 360.0) lon -= 360.0;

                    double map_albedo = albedo_map.getValue(lon, lat);
                    
                    if (map_albedo != albedo_map.getMissingValue() && 
                        map_albedo >= 0.0 && map_albedo <= 1.0) {
                        face_albedos[f] = map_albedo;
                        interpolation_count++;
                    }
                }
            }
            
            std::cout << "Bilinear interpolation added albedos for " << interpolation_count 
                      << " more faces" << std::endl;
            
            // Third pass: copy the value of the nearest facet that has one. The
            // search is over all facets, so it costs O(n_gaps n_faces).
            int remaining_gaps = num_faces - direct_averaging_count - interpolation_count;
            if (remaining_gaps > 0) {
                std::cout << "Filling remaining " << remaining_gaps << " gaps with nearest neighbors..." << std::endl;
                
                std::vector<bool> has_valid_albedo(num_faces);
                for (size_t f = 0; f < num_faces; f++) {
                    has_valid_albedo[f] = (face_albedos[f] != DEFAULT_ALBEDO);
                }
                
                int filled_count = 0;
                for (size_t f = 0; f < num_faces; f++) {
                    if (!has_valid_albedo[f]) {
                        double min_distance = std::numeric_limits<double>::max();
                        size_t nearest_face = f;
                        
                        for (size_t other_f = 0; other_f < num_faces; other_f++) {
                            if (has_valid_albedo[other_f]) {
                                // Distance sqrt(dlat^2 + dlon^2) [deg], with dlon
                                // wrapped to [-180, 180] and not scaled by cos(lat)
                                double dlat = mesh->latitudes[f] - mesh->latitudes[other_f];
                                double dlon = mesh->longitudes[f] - mesh->longitudes[other_f];
                                
                                if (dlon > 180.0) dlon -= 360.0;
                                if (dlon < -180.0) dlon += 360.0;
                                
                                double dist = std::sqrt(dlat*dlat + dlon*dlon);
                                
                                if (dist < min_distance) {
                                    min_distance = dist;
                                    nearest_face = other_f;
                                }
                            }
                        }
                        
                        if (nearest_face != f) {
                            face_albedos[f] = face_albedos[nearest_face];
                            filled_count++;
                        }
                    }
                }
                
                std::cout << "Nearest neighbor filling added albedos for " << filled_count 
                          << " remaining faces" << std::endl;
            }
        }
        
        std::cout << "\nPerforming final quality check on albedo values..." << std::endl;
        fixOutOfRangeAlbedos(face_albedos, mesh);
        
        // Clamp to [MIN_SAFE_ALBEDO, 1]. Zero, negative, NaN and infinite values
        // become MIN_SAFE_ALBEDO.
        std::cout << "\nPerforming detailed numerical validation..." << std::endl;
        int numerical_issues_fixed = 0;
        const double MIN_SAFE_ALBEDO = 0.01;

        for (size_t f = 0; f < face_albedos.size(); f++) {
            if (face_albedos[f] == 0.0 || std::isnan(face_albedos[f]) || 
                std::isinf(face_albedos[f]) || face_albedos[f] < 0.0) {
                
                face_albedos[f] = MIN_SAFE_ALBEDO;  // Use minimal safe value
                numerical_issues_fixed++;
            }
            
            if (face_albedos[f] < MIN_SAFE_ALBEDO) {
                face_albedos[f] = MIN_SAFE_ALBEDO;
                numerical_issues_fixed++;
            }
            else if (face_albedos[f] > 1.0) {
                face_albedos[f] = 1.0;
                numerical_issues_fixed++;
            }
        }

        if (numerical_issues_fixed > 0) {
            std::cout << "WARNING: Fixed " << numerical_issues_fixed 
                    << " potential numerical instability issues!" << std::endl;
        } else {
            std::cout << "No numerical stability issues found." << std::endl;
        }
        
        // A value equal to the map's missing value, or invalid, becomes DEFAULT_ALBEDO
        std::cout << "Performing final validation to catch missing values..." << std::endl;
        int missing_values_fixed = 0;
        for (size_t f = 0; f < face_albedos.size(); f++) {
            if (face_albedos[f] == albedo_map.getMissingValue() || 
                std::isnan(face_albedos[f]) || 
                std::isinf(face_albedos[f]) ||
                face_albedos[f] < 0.0 || 
                face_albedos[f] > 1.0) {
                    
                face_albedos[f] = DEFAULT_ALBEDO;
                missing_values_fixed++;
            }
        }

        if (missing_values_fixed > 0) {
            std::cout << "WARNING: Fixed " << missing_values_fixed << " missing or invalid values!" << std::endl;
        } else {
            std::cout << "No missing or invalid values found." << std::endl;
        }
        
        double min_albedo = 1.0;
        double max_albedo = 0.0;
        double sum_albedo = 0.0;
        
        for (size_t f = 0; f < num_faces; f++) {
            min_albedo = std::min(min_albedo, face_albedos[f]);
            max_albedo = std::max(max_albedo, face_albedos[f]);
            sum_albedo += face_albedos[f];
        }
        
        double mean_albedo = sum_albedo / num_faces;
        
        std::cout << "Final albedo range: " << min_albedo << " to " << max_albedo 
                  << " (mean: " << mean_albedo << ")" << std::endl;
        
        // Body name for the output file, from the input file name, else Europa
        std::string body_name = "Europa";

        std::filesystem::path input_path(input_map);
        std::string filename = input_path.filename().string();
        std::transform(filename.begin(), filename.end(), filename.begin(), ::tolower);

        if (filename.find("lunar") != std::string::npos || filename.find("moon") != std::string::npos) {
            body_name = "Moon";
        } else if (filename.find("mercury") != std::string::npos) {
            body_name = "Mercury";
        } else if (filename.find("europa") != std::string::npos) {
            body_name = "Europa";
        } else if (filename.find("mars") != std::string::npos) {
            body_name = "Mars";
        } else if (filename.find("enceladus") != std::string::npos) {
            body_name = "Enceladus";
        } else if (filename.find("titan") != std::string::npos) {
            body_name = "Titan";
        } else if (filename.find("ceres") != std::string::npos) {
            body_name = "Ceres";
        }

        std::cout << "Generating albedo map for body: " << body_name << std::endl;
        std::string output_file = output_dir + "/" + body_name + "_Albedo_res" + std::to_string(resolution) + ".bin";
        exportAlbedoMapToFile(output_file, face_albedos);
        std::cout << "Saved face albedo map to " << output_file << std::endl;
    }
    
    std::cout << "\nComplete! Generated albedo maps for mesh resolutions " 
              << min_resolution << " to " << max_resolution << std::endl;
    
    return 0;
}

/**
 * @brief Replace albedos outside [0.01, 0.99] by an inverse-distance mean of
 *        nearby in-range facets.
 *
 * For each such facet the in-range facets within 30 deg are found, with
 * distance sqrt(dlat^2 + dlon^2) [deg] (dlon wrapped, not scaled by cos(lat)).
 * The 12 nearest are averaged with weights 1/(d + 0.001). A facet with no
 * in-range facet within 30 deg keeps its value.
 *
 * @param face_albedos Per-facet albedos, modified in place
 * @param mesh         Mesh giving the facet latitudes and longitudes [deg]
 */
void fixOutOfRangeAlbedos(std::vector<double>& face_albedos, const std::shared_ptr<Mesh>& mesh) {
    const size_t num_faces = face_albedos.size();
    if (num_faces == 0) return;
    
    std::vector<size_t> problematic_faces;
    for (size_t f = 0; f < num_faces; f++) {
        if (face_albedos[f] < MIN_REASONABLE_ALBEDO || face_albedos[f] > MAX_REASONABLE_ALBEDO) {
            problematic_faces.push_back(f);
        }
    }
    
    if (problematic_faces.empty()) {
        std::cout << "No unreasonable albedo values found." << std::endl;
        return;
    }
    
    std::cout << "Found " << problematic_faces.size() << " faces with unreasonable albedo values ("
              << (100.0 * problematic_faces.size() / num_faces) << "%)." << std::endl;
    
    int fixed_count = 0;
    
    #pragma omp parallel for reduction(+:fixed_count)
    for (size_t i = 0; i < problematic_faces.size(); i++) {
        size_t f = problematic_faces[i];
        
        std::vector<std::pair<size_t, double>> valid_neighbors; // facet index, distance [deg]
        
        for (size_t other_f = 0; other_f < num_faces; other_f++) {
            if (other_f == f || 
                face_albedos[other_f] < MIN_REASONABLE_ALBEDO || 
                face_albedos[other_f] > MAX_REASONABLE_ALBEDO) {
                continue;
            }
            
            double dlat = mesh->latitudes[f] - mesh->latitudes[other_f];
            double dlon = mesh->longitudes[f] - mesh->longitudes[other_f];
            
            if (dlon > 180.0) dlon -= 360.0;
            if (dlon < -180.0) dlon += 360.0;
            
            double dist = std::sqrt(dlat*dlat + dlon*dlon);
            
            if (dist <= 30.0) {
                valid_neighbors.push_back({other_f, dist});
            }
        }
        
        if (!valid_neighbors.empty()) {
            std::sort(valid_neighbors.begin(), valid_neighbors.end(), 
                    [](const auto& a, const auto& b) { return a.second < b.second; });
            
            const size_t max_neighbors = 12;
            if (valid_neighbors.size() > max_neighbors) {
                valid_neighbors.resize(max_neighbors);
            }
            
            // Inverse-distance weights. The 0.001 deg offset keeps a
            // coincident facet finite.
            double sum_weights = 0.0;
            double weighted_sum = 0.0;
            
            for (const auto& [neighbor_f, dist] : valid_neighbors) {
                double weight = 1.0 / (dist + 0.001);
                sum_weights += weight;
                weighted_sum += weight * face_albedos[neighbor_f];
            }
            
            face_albedos[f] = weighted_sum / sum_weights;
            fixed_count++;
        }
    }
    
    std::cout << "Fixed " << fixed_count << " faces with unreasonable albedo values ("
              << (100.0 * fixed_count / problematic_faces.size()) << "% of problematic faces)." << std::endl;
    
    int remaining_bad = problematic_faces.size() - fixed_count;
    if (remaining_bad > 0) {
        std::cout << "Warning: " << remaining_bad << " faces still have unreasonable albedo values." << std::endl;
    }
}

/**
 * @brief Write per-facet albedos in the engine's binary albedo format.
 *
 * Layout, in native byte order: the facet count as size_t (8 bytes on 64-bit
 * builds), then one float64 albedo per facet. importAlbedoMapFromFile() in
 * ptm_thermal_sim reads the same layout and rejects a file whose size is not
 * 8 + 8 n bytes. Errors are printed, not returned.
 *
 * @param filename Output path. Missing parent directories are created.
 * @param albedos  Albedo of each facet
 */
void exportAlbedoMapToFile(const std::string& filename, const std::vector<double>& albedos) {
    try {
        std::filesystem::path filePath(filename);
        std::filesystem::create_directories(filePath.parent_path());
        
        std::ofstream file(filename, std::ios::binary);
        if (!file) {
            std::cerr << "Failed to open file for writing: " << filename << std::endl;
            return;
        }
        
        // Header: facet count as size_t
        size_t num_faces = albedos.size();
        if (num_faces == 0) {
            std::cerr << "Warning: Exporting empty albedo map" << std::endl;
        }
        
        file.write(reinterpret_cast<char*>(&num_faces), sizeof(num_faces));
        
        if (!file.good()) {
            std::cerr << "Error writing header to file: " << filename << std::endl;
            return;
        }
        
        // Albedos as float64
        file.write(reinterpret_cast<const char*>(albedos.data()), num_faces * sizeof(double));
        
        if (!file.good()) {
            std::cerr << "Error writing data to file: " << filename << std::endl;
            return;
        }
        
        file.flush();
        file.close();
        
        if (std::filesystem::exists(filename)) {
            std::cout << "Successfully wrote " << num_faces << " albedo values to " << filename << std::endl;
        } else {
            std::cerr << "File writing verification failed: " << filename << std::endl;
        }
    }
    catch (const std::exception& e) {
        std::cerr << "Exception during file export: " << e.what() << std::endl;
    }
}

/**
 * @brief Read a per-facet albedo file written by exportAlbedoMapToFile().
 *
 * Not called in this program.
 *
 * @param filename Path of the .bin file
 * @return The albedos, or an empty vector if the file is missing or its size
 *         is not sizeof(size_t) + 8 n bytes.
 */
std::vector<double> importAlbedoMapFromFile(const std::string& filename) {
    try {
        if (!std::filesystem::exists(filename)) {
            std::cerr << "File does not exist: " << filename << std::endl;
            return {};
        }
        
        std::uintmax_t fileSize = std::filesystem::file_size(filename);
        if (fileSize < sizeof(size_t)) {
            std::cerr << "File too small to be valid: " << filename << std::endl;
            return {};
        }
        
        std::ifstream file(filename, std::ios::binary);
        if (!file) {
            std::cerr << "Failed to open file for reading: " << filename << std::endl;
            return {};
        }
        
        size_t num_faces = 0;
        file.read(reinterpret_cast<char*>(&num_faces), sizeof(num_faces));
        
        // The file must hold exactly the header and num_faces float64 values
        size_t expected_size = sizeof(size_t) + num_faces * sizeof(double);
        if (expected_size != fileSize) {
            std::cerr << "File size mismatch. Expected: " << expected_size 
                      << ", Actual: " << fileSize << std::endl;
            return {};
        }
        
        std::vector<double> albedos(num_faces);
        
        file.read(reinterpret_cast<char*>(albedos.data()), num_faces * sizeof(double));
        
        if (!file.good() && !file.eof()) {
            std::cerr << "Error reading data from file: " << filename << std::endl;
            return {};
        }
        
        std::cout << "Successfully read " << num_faces << " albedo values from " << filename << std::endl;
        return albedos;
    }
    catch (const std::exception& e) {
        std::cerr << "Exception during file import: " << e.what() << std::endl;
        return {};
    }
}