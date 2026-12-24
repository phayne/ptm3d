/**
 * @file dem_mesh_generator.cpp
 * @brief Global icosphere meshes displaced by a DEM, written as topo_<body>_ico<N>.bin.
 *
 * For each icosphere resolution in a range, every vertex takes the DEM height
 * at its latitude and longitude by bilinear interpolation, and is moved to radius
 * body_radius + height along its direction. Heights are stored value * scale +
 * offset [m] (dem_elevation.h). Vertices with no valid sample take the height of
 * the nearest vertex that has one. The DEM must be in geographic coordinates or
 * in a simple cylindrical projection with standard parallel 0. It should cover
 * the globe. A point outside a regional map is clamped to the map edge
 * (SpatialMap::getValue), so such vertices take edge heights and are not filled
 * from neighbors.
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
#include <gdal.h>
#include <gdal_priv.h>
#include "dem_elevation_gdal.h"
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace ptm;

namespace {
    // Accepted range of a sampled DEM value. It is compared with the stored value
    // before scale and offset, so it is +-30 km only for a scale of 1 m and offset 0.
    constexpr double MIN_REASONABLE_ELEVATION = -30000.0;
    constexpr double MAX_REASONABLE_ELEVATION = 30000.0;
    // Height given to a vertex with no valid neighbor
    constexpr double DEFAULT_ELEVATION = 0.0;              // [m]
    // Default body radius, the mean radius of the Moon
    constexpr double MEAN_LUNAR_RADIUS = 1737400.0;        // [m]
}

/// Print a one-line progress bar, overwritten in place. Same as in albedo_map_generator.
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

// Defined after main()
void fixOutOfRangeElevations(
    std::vector<double>& vertex_elevations,
    const std::shared_ptr<Mesh>& mesh,
    double default_elevation = DEFAULT_ELEVATION);

/**
 * @brief Check that map bounds look like degrees.
 * @param lon_min, lon_max Longitude bounds [deg]
 * @param lat_min, lat_max Latitude bounds [deg]
 * @return true if every |lon| <= 360, every |lat| <= 90, and both ranges span at least 0.1 deg.
 */
bool areCoordinatesReasonable(double lon_min, double lon_max, double lat_min, double lat_max) {
    if (std::abs(lon_min) > 360 || std::abs(lon_max) > 360) {
        return false;
    }
    
    if (std::abs(lat_min) > 90 || std::abs(lat_max) > 90) {
        return false;
    }
    
    if (std::abs(lon_max - lon_min) < 0.1 || std::abs(lat_max - lat_min) < 0.1) {
        return false;
    }
    
    return true;
}

/**
 * @brief Read band 1 of a DEM into an equirectangular SpatialMap of stored values.
 *
 * The map holds the values as stored (no scale or offset), with NaN and the band's
 * NoData value (-9999 if none is declared) replaced by the map's missing value.
 * The bounds come from the geotransform, taken as north up (rotation terms are
 * ignored), so the raster must be geographic or simple cylindrical. A raster of
 * more than 1e9 pixels is reduced by block averaging of the valid pixels.
 * @param map         Output map
 * @param filename    DEM path, any format GDAL reads
 * @param mean_radius Body radius for converting projected bounds to degrees [m]
 * @param elev_meta   Output elevation scale, offset and unit as the file gives them
 * @return false if the file cannot be read or its bounds are not plausible degrees.
 */
bool loadDEMToSpatialMap(SpatialMap& map, const std::string& filename,
                         double mean_radius,
                         ptm::dem::BandElevationMetadata& elev_meta) {
    GDALAllRegister();
    
    GDALDatasetH dataset = GDALOpen(filename.c_str(), GA_ReadOnly);
    if (!dataset) {
        std::cerr << "Error: Failed to open DEM: " << filename << std::endl;
        return false;
    }
    // Scale, offset and unit as the file gives them. main() converts them to
    // meters with the rule in dem_elevation.h.
    {
        GDALRasterBandH b1 = GDALGetRasterBand(dataset, 1);
        if (!b1) {
            std::cerr << "Error: Failed to get raster band 1" << std::endl;
            GDALClose(dataset);
            return false;
        }
        try {
            elev_meta = ptm::dem::readBandElevationMetadata(
                GDALDataset::FromHandle(dataset), GDALRasterBand::FromHandle(b1));
        } catch (const ptm::dem::DemElevationError& e) {
            std::cerr << "ERROR: cannot read the heights of " << filename << ": " << e.what() << std::endl;
            GDALClose(dataset);
            return false;
        }
    }
    
    int width  = GDALGetRasterXSize(dataset);
    int height = GDALGetRasterYSize(dataset);

    // Larger rasters are block averaged on read
    const size_t MAX_PIXELS = 1000000000;
    const size_t pixel_count = static_cast<size_t>(width) * height;
    
    std::cout << "DEM dimensions: " << width << " x " << height << " (" 
              << pixel_count << " pixels)" << std::endl;
    
    double geotransform[6];
    if (GDALGetGeoTransform(dataset, geotransform) != CE_None) {
        std::cerr << "Error: Failed to read GeoTransform" << std::endl;
        GDALClose(dataset);
        return false;
    }
    
    std::cout << "Geotransform values:" << std::endl;
    std::cout << "  Origin X: " << geotransform[0] << std::endl;
    std::cout << "  Pixel Width: " << geotransform[1] << std::endl;
    std::cout << "  Row Rotation: " << geotransform[2] << std::endl;
    std::cout << "  Origin Y: " << geotransform[3] << std::endl;
    std::cout << "  Column Rotation: " << geotransform[4] << std::endl;
    std::cout << "  Pixel Height: " << geotransform[5] << std::endl;
    
    // Outer edges of the raster, north up (geotransform[5] < 0)
    double lon_min = geotransform[0];
    double lon_max = lon_min + width * geotransform[1];
    double lat_max = geotransform[3];
    double lat_min = lat_max + height * geotransform[5];

    // Simple cylindrical rasters with standard parallel 0, such as the LOLA
    // LDEM and SLDEM2015 products, give bounds in meters: x = R lon, y = R lat,
    // with the angles in radians. A bound larger than 720 in magnitude cannot be
    // degrees, so all four are converted with R = mean_radius (argument 5).
    if (std::abs(lon_min) > 720.0 || std::abs(lon_max) > 720.0 ||
        std::abs(lat_min) > 720.0 || std::abs(lat_max) > 720.0) {
        const double R = mean_radius;     // [m]
        const double rad_to_deg = 180.0 / M_PI;
        std::cout << "Detected projected (metric) coordinates; converting to "
                  << "degrees using R = " << R << " m\n";
        lon_min = lon_min * rad_to_deg / R;
        lon_max = lon_max * rad_to_deg / R;
        lat_min = lat_min * rad_to_deg / R;
        lat_max = lat_max * rad_to_deg / R;
        // Rounding of the radius in the projection can put the edges of a global
        // raster a fraction of a pixel beyond +-90 or +-180 deg. Clamping keeps
        // areCoordinatesReasonable from rejecting it.
        lat_min = std::max(-90.0, std::min(90.0, lat_min));
        lat_max = std::max(-90.0, std::min(90.0, lat_max));
        lon_min = std::max(-360.0, std::min(360.0, lon_min));
        lon_max = std::max(-360.0, std::min(360.0, lon_max));
    }

    std::cout << "Initial coordinate range calculation:" << std::endl;
    std::cout << "  Longitude: " << lon_min << " to " << lon_max << " degrees" << std::endl;
    std::cout << "  Latitude: " << lat_min << " to " << lat_max << " degrees" << std::endl;
    
    if (!areCoordinatesReasonable(lon_min, lon_max, lat_min, lat_max)) {
        GDALClose(dataset);
        return false;
    }
    
    // Block average by an integer factor f = ceil(sqrt(pixels / MAX_PIXELS)),
    // reading the band in 1024 x 1024 tiles. Each output pixel is the mean of the
    // valid values in its f x f block, or NoData if there are none. The bounds
    // are kept, while the size is the original divided by f and rounded down.
    if (pixel_count > MAX_PIXELS) {
        int downsample_factor = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(pixel_count) / MAX_PIXELS)));
        int new_width = width / downsample_factor;
        int new_height = height / downsample_factor;
        
        std::cout << "DEM is too large to load in memory. Downsampling by factor " 
                  << downsample_factor << " to " << new_width << " x " << new_height << std::endl;
        
        GDALRasterBandH band = GDALGetRasterBand(dataset, 1);
        if (!band) {
            std::cerr << "Error: Failed to get raster band 1" << std::endl;
            GDALClose(dataset);
            return false;
        }
        
        int has_nodata = 0;
        double nodata = GDALGetRasterNoDataValue(band, &has_nodata);
        if (!has_nodata) {
            nodata = -9999.0; // Used when the band declares none
        }
        
        std::vector<float> downsampled_data(new_width * new_height, nodata);
        
        const int TILE_SIZE = 1024; // [pixels]
        std::cout << "Processing DEM in tiles..." << std::endl;
        
        int num_tiles_x = (width + TILE_SIZE - 1) / TILE_SIZE;
        int num_tiles_y = (height + TILE_SIZE - 1) / TILE_SIZE;
        int total_tiles = num_tiles_x * num_tiles_y;
        int tiles_processed = 0;
        
        for (int ty = 0; ty < num_tiles_y; ty++) {
            for (int tx = 0; tx < num_tiles_x; tx++) {
                int x_start = tx * TILE_SIZE;
                int y_start = ty * TILE_SIZE;
                int x_end = std::min(x_start + TILE_SIZE, width);
                int y_end = std::min(y_start + TILE_SIZE, height);
                int tile_width = x_end - x_start;
                int tile_height = y_end - y_start;
                
                std::vector<float> tile_data(tile_width * tile_height);
                
                CPLErr err = GDALRasterIO(band, GF_Read, x_start, y_start, tile_width, tile_height,
                                          tile_data.data(), tile_width, tile_height, GDT_Float32, 0, 0);
                
                if (err != CE_None) {
                    std::cerr << "Error reading DEM tile data." << std::endl;
                    GDALClose(dataset);
                    return false;
                }
                
                // Blocks start at multiples of the factor within each tile, and a block
                // goes to output cell (tile start + offset)/f rounded down. Unless
                // TILE_SIZE is a multiple of the factor, the blocks of a later tile are
                // offset from the output grid by up to f - 1 pixels, and the cell at a
                // tile edge is written twice, keeping the later block.
                for (int y = 0; y < tile_height; y += downsample_factor) {
                    for (int x = 0; x < tile_width; x += downsample_factor) {
                        int valid_count = 0;
                        float sum = 0.0f;
                        
                        for (int sy = 0; sy < downsample_factor && y + sy < tile_height; sy++) {
                            for (int sx = 0; sx < downsample_factor && x + sx < tile_width; sx++) {
                                float val = tile_data[(y + sy) * tile_width + (x + sx)];
                                if (val != nodata && !std::isnan(val)) {
                                    sum += val;
                                    valid_count++;
                                }
                            }
                        }
                        
                        int out_x = (x_start + x) / downsample_factor;
                        int out_y = (y_start + y) / downsample_factor;
                        
                        if (valid_count > 0 && out_x < new_width && out_y < new_height) {
                            downsampled_data[out_y * new_width + out_x] = sum / valid_count;
                        }
                    }
                }
                
                tiles_processed++;
                if (tiles_processed % 10 == 0 || tiles_processed == total_tiles) {
                    int percent = (100 * tiles_processed) / total_tiles;
                    std::cout << "\rProcessing tiles: " << percent << "% complete (" 
                              << tiles_processed << "/" << total_tiles << ")" << std::flush;
                }
            }
        }
        
        std::cout << std::endl;
        
        // Count missing values and find the range of the valid ones
        float min_val = std::numeric_limits<float>::max();
        float max_val = -std::numeric_limits<float>::max();
        int nan_count = 0;
        
        for (size_t i = 0; i < downsampled_data.size(); i++) {
            if (std::isnan(downsampled_data[i]) || downsampled_data[i] == nodata) {
                downsampled_data[i] = nodata;
                nan_count++;
            } else {
                min_val = std::min(min_val, downsampled_data[i]);
                max_val = std::max(max_val, downsampled_data[i]);
            }
        }
        
        if (nan_count > 0) {
            std::cout << "Warning: " << nan_count << " nodata/NaN values in downsampled DEM." << std::endl;
        }
        
        std::cout << "Downsampled DEM elevation range: " << min_val << " to " << max_val << " meters" << std::endl;
        
        bool success = map.initializeFromData(
            downsampled_data.data(), 
            new_width, 
            new_height, 
            lon_min, 
            lon_max, 
            lat_min, 
            lat_max, 
            MapProjection::EQUIRECTANGULAR,
            nodata
        );
        
        GDALClose(dataset);
        
        if (success) {
            std::cout << "Initialized DEM with coordinate range:" << std::endl;
            std::cout << "  Longitude: " << map.getLonMin() << " to " << map.getLonMax() << " degrees" << std::endl;
            std::cout << "  Latitude: " << map.getLatMin() << " to " << map.getLatMax() << " degrees" << std::endl;
        }
        
        return success;
    } else {
        // Read the whole band at full resolution
        GDALRasterBandH band = GDALGetRasterBand(dataset, 1);
        if (!band) {
            std::cerr << "Error: Failed to get raster band 1" << std::endl;
            GDALClose(dataset);
            return false;
        }
        
        int has_nodata = 0;
        double nodata = GDALGetRasterNoDataValue(band, &has_nodata);
        if (!has_nodata) {
            nodata = -9999.0; // Used when the band declares none
        }
        
        std::vector<float> data(width * height);
        CPLErr err = GDALRasterIO(band, GF_Read, 0, 0, width, height, data.data(),
                                  width, height, GDT_Float32, 0, 0);
        
        if (err != CE_None) {
            std::cerr << "Error reading DEM data." << std::endl;
            GDALClose(dataset);
            return false;
        }
        
        // NaN and the declared NoData value become the map's missing value
        float min_val = std::numeric_limits<float>::max();
        float max_val = -std::numeric_limits<float>::max();
        int nan_count = 0;
        
        for (size_t i = 0; i < data.size(); i++) {
            if (std::isnan(data[i]) || (has_nodata && data[i] == nodata)) {
                data[i] = nodata;
                nan_count++;
            } else {
                min_val = std::min(min_val, data[i]);
                max_val = std::max(max_val, data[i]);
            }
        }
        
        if (nan_count > 0) {
            std::cout << "Warning: " << nan_count << " nodata/NaN values in DEM." << std::endl;
        }
        
        std::cout << "DEM elevation range: " << min_val << " to " << max_val << " meters" << std::endl;
        
        bool success = map.initializeFromData(
            data.data(), 
            width, 
            height, 
            lon_min, 
            lon_max, 
            lat_min, 
            lat_max, 
            MapProjection::EQUIRECTANGULAR,
            nodata
        );
        
        GDALClose(dataset);
        
        if (success) {
            std::cout << "Initialized DEM with coordinate range:" << std::endl;
            std::cout << "  Longitude: " << map.getLonMin() << " to " << map.getLonMax() << " degrees" << std::endl;
            std::cout << "  Latitude: " << map.getLatMin() << " to " << map.getLatMax() << " degrees" << std::endl;
        }
        
        return success;
    }
}

/**
 * @brief Longitude margin for map edges at an icosphere resolution, printed and returned.
 *
 * Returns 2.5 x 360/(5 x 4^N) deg, clamped to [0.5, 5] deg. The icosphere edge
 * is about 63.4/2^N deg long, so the unclamped term is not the triangle size for
 * N > 0. Same as in albedo_map_generator. main() does not use the result.
 * @param resolution Icosphere subdivision level N
 * @return Margin [deg].
 */
double calculateLongitudeBuffer(int resolution) {
    double base_triangle_size = 360.0 / (std::pow(4, resolution) * 5);
    double buffer = std::min(5.0, std::max(0.5, base_triangle_size * 2.5));
    
    std::cout << "Using longitude boundary buffer of " << buffer 
              << "° for mesh resolution " << resolution << std::endl;
    
    return buffer;
}

/**
 * @brief Write a DEM-displaced icosphere mesh for each resolution from min_res to max_res.
 *
 * Arguments: dem_file output_dir [min_res=3] [max_res=7] [body_radius=1737400 m]
 * [elevation_scale] [elevation_offset]. A scale or offset that is absent or "-"
 * comes from the file metadata (dem_elevation.h). The body name in the output file
 * name is taken from the DEM file name (Moon if none is recognized).
 * @return 0 on success, 1 on a usage or input error.
 */
int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "Usage: " << argv[0] << " <dem_file.tif> <output_dir> [min_res] [max_res] [body_radius] [elevation_scale] [elevation_offset]" << std::endl;
        std::cout << "  dem_file.tif: High-resolution DEM file (TIFF/GeoTIFF)" << std::endl;
        std::cout << "  output_dir: Output directory for generated meshes" << std::endl;
        std::cout << "  min_res: Minimum resolution level (default: 3)" << std::endl;
        std::cout << "  max_res: Maximum resolution level (default: 7)" << std::endl;
        std::cout << "  body_radius: Mean radius of body in meters (default: 1737400 for Moon)" << std::endl;
        std::cout << "  elevation_scale: Meters per stored value (default or '-': the file's scale" << std::endl;
        std::cout << "                   metadata times its unit, e.g. 0.5 for a LOLA .IMG read through" << std::endl;
        std::cout << "                   its .LBL; 1 for a float raster without it; required for an" << std::endl;
        std::cout << "                   integer raster without it)" << std::endl;
        std::cout << "  elevation_offset: Meters added to every height (default or '-': the file's" << std::endl;
        std::cout << "                   offset; one larger than 100 km is the reference radius, so" << std::endl;
        std::cout << "                   heights are taken relative to body_radius)" << std::endl;
        return 1;
    }

    std::string input_dem = argv[1];
    std::string output_dir = argv[2];
    int min_resolution = (argc > 3) ? std::stoi(argv[3]) : 3;
    int max_resolution = (argc > 4) ? std::stoi(argv[4]) : 7;
    double mean_radius = (argc > 5) ? std::stod(argv[5]) : MEAN_LUNAR_RADIUS;
    // Scale and offset from the command line. Absent or "-" means from the file
    // metadata (dem_elevation.h). There is no fixed default, since products differ:
    // a LOLA .IMG read through its .LBL has 0.5 m per stored value, an SfS GeoTIFF
    // stores meters.
    auto positional = [&](int i) -> std::optional<double> {
        if (argc > i && std::string(argv[i]) != "-") return std::stod(argv[i]);
        return std::nullopt;
    };
    const std::optional<double> user_scale = positional(6);
    const std::optional<double> user_offset = positional(7);
    
    std::filesystem::create_directories(output_dir);
    
    std::cout << "Loading high-resolution DEM: " << input_dem << std::endl;
    SpatialMap dem_map;

    ptm::dem::BandElevationMetadata elev_meta;
    if (!loadDEMToSpatialMap(dem_map, input_dem, mean_radius, elev_meta)) {
        std::cerr << "Fatal error: Could not load the DEM. Exiting." << std::endl;
        return 1;
    }
    double elevation_scale = 1.0, elevation_offset = 0.0;
    try {
        auto t = ptm::dem::resolve(elev_meta.scale, elev_meta.offset, elev_meta.unit,
                                   elev_meta.is_integer, user_scale, user_offset, mean_radius);
        elevation_scale = t.scale;
        elevation_offset = t.offset;
        std::cout << "Elevation: " << t.describe() << std::endl;
        for (const auto& w : t.warnings) std::cerr << "WARNING: " << w << std::endl;
    } catch (const ptm::dem::DemElevationError& e) {
        std::cerr << "ERROR: cannot convert " << input_dem << " to heights: " << e.what()
                  << " (dem_mesh_generator: elevation_scale and elevation_offset are the 6th and"
                  << " 7th arguments)" << std::endl;
        return 1;
    }
    
    std::cout << "Loaded DEM: " << dem_map.getWidth() << "x" << dem_map.getHeight() << " pixels" << std::endl;
    std::cout << "Longitude range: " << dem_map.getLonMin() << " to " << dem_map.getLonMax() << " degrees" << std::endl;
    std::cout << "Latitude range: " << dem_map.getLatMin() << " to " << dem_map.getLatMax() << " degrees" << std::endl;
    std::cout << "Elevation range: " << dem_map.getMin() << " to " << dem_map.getMax() << " meters" << std::endl;
    
    for (int resolution = min_resolution; resolution <= max_resolution; resolution++) {
        std::cout << "\nGenerating mesh for resolution " << resolution << "..." << std::endl;
        
        // Undisplaced icosphere with resolution subdivisions (20 x 4^resolution faces)
        MeshUtils meshUtils;
        meshUtils.setMeshResolution(resolution);
        auto mesh = meshUtils.getMesh();
        
        // Stored DEM value per vertex. Zero marks a vertex without a valid sample.
        std::vector<double> vertex_elevations(mesh->vertices.size(), 0.0);
        
        // Prints the longitude buffer; the value is not used below
        calculateLongitudeBuffer(resolution);
        
        // Sample the DEM at each vertex's latitude and longitude [deg, lon in 0-360]
        std::cout << "Mapping DEM elevations to vertices..." << std::endl;
        
        int valid_elevations = 0;
        
        #pragma omp parallel for reduction(+:valid_elevations)
        for (size_t v = 0; v < mesh->vertices.size(); v++) {
            auto lat_lon = meshUtils.latLonFromCartesian(
                mesh->vertices[v][0], 
                mesh->vertices[v][1], 
                mesh->vertices[v][2]
            );
            
            double lat = lat_lon.first;
            double lon = lat_lon.second;
            
            // Bilinear interpolation, periodic in longitude for a global map
            double elevation = dem_map.getValue(lon, lat);
            
            if (elevation != dem_map.getMissingValue() && 
                elevation >= MIN_REASONABLE_ELEVATION && 
                elevation <= MAX_REASONABLE_ELEVATION) {
                vertex_elevations[v] = elevation;
                valid_elevations++;
            }
        }
        
        std::cout << "Found valid elevations for " << valid_elevations << " of " 
                  << mesh->vertices.size() << " vertices (" 
                  << (100.0 * valid_elevations / mesh->vertices.size()) << "%)" << std::endl;
        
        // Vertices without a valid sample take the value of the nearest vertex
        // (straight-line distance on the undisplaced sphere) that has one. A vertex
        // whose sample equals 0 is treated as missing too.
        if (valid_elevations < mesh->vertices.size()) {
            std::cout << "Filling " << (mesh->vertices.size() - valid_elevations) 
                      << " vertices with missing elevations..." << std::endl;
            
            std::vector<size_t> missing_vertices;
            std::vector<size_t> valid_vertices;
            
            for (size_t v = 0; v < mesh->vertices.size(); v++) {
                if (vertex_elevations[v] == 0.0) {
                    missing_vertices.push_back(v);
                } else {
                    valid_vertices.push_back(v);
                }
            }
            
            // Brute-force search, O(missing x valid)
            int filled = 0;
            
            #pragma omp parallel for reduction(+:filled)
            for (size_t i = 0; i < missing_vertices.size(); i++) {
                size_t missing_idx = missing_vertices[i];
                double min_distance = std::numeric_limits<double>::max();
                double best_elevation = DEFAULT_ELEVATION;
                
                for (size_t j = 0; j < valid_vertices.size(); j++) {
                    size_t valid_idx = valid_vertices[j];
                    
                    double dx = mesh->vertices[missing_idx][0] - mesh->vertices[valid_idx][0];
                    double dy = mesh->vertices[missing_idx][1] - mesh->vertices[valid_idx][1];
                    double dz = mesh->vertices[missing_idx][2] - mesh->vertices[valid_idx][2];
                    double distance = std::sqrt(dx*dx + dy*dy + dz*dz);
                    
                    if (distance < min_distance) {
                        min_distance = distance;
                        best_elevation = vertex_elevations[valid_idx];
                    }
                }
                
                vertex_elevations[missing_idx] = best_elevation;
                filled++;
                
                if (i % 1000 == 0 || i == missing_vertices.size() - 1) {
                    #pragma omp critical
                    {
                        printProgressBar(i + 1, missing_vertices.size());
                    }
                }
            }
            
            std::cout << "\nFilled " << filled << " vertices with nearest-neighbor interpolation." << std::endl;
        }
        
        // Move each vertex along its direction to radius mean_radius + height
        std::cout << "Applying elevations to create final mesh..." << std::endl;
        
        auto original_vertices = mesh->vertices;
        
        for (size_t v = 0; v < mesh->vertices.size(); v++) {
            double x = original_vertices[v][0];
            double y = original_vertices[v][1];
            double z = original_vertices[v][2];
            double length = std::sqrt(x*x + y*y + z*z);
            
            x /= length;
            y /= length;
            z /= length;
            
            // Height [m] = stored value * scale + offset
            double h = vertex_elevations[v] * elevation_scale;
            if (elevation_offset != 0.0) h += elevation_offset;
            double radius = mean_radius + h;
            
            mesh->vertices[v][0] = x * radius;
            mesh->vertices[v][1] = y * radius;
            mesh->vertices[v][2] = z * radius;
        }
        
        // Radius statistics for the log
        double min_radius = std::numeric_limits<double>::max();
        double max_radius = -std::numeric_limits<double>::max();
        double sum_radius = 0.0;
        
        for (const auto& v : mesh->vertices) {
            double r = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
            min_radius = std::min(min_radius, r);
            max_radius = std::max(max_radius, r);
            sum_radius += r;
        }
        
        double mean_vertex_radius = sum_radius / mesh->vertices.size();
        double radius_range = max_radius - min_radius;
        
        std::cout << "Vertex radius statistics:" << std::endl;
        std::cout << "  Min radius: " << min_radius << " meters" << std::endl;
        std::cout << "  Max radius: " << max_radius << " meters" << std::endl;
        std::cout << "  Mean radius: " << mean_vertex_radius << " meters" << std::endl;
        std::cout << "  Radius range: " << radius_range << " meters (" 
                  << (100.0 * radius_range / mean_vertex_radius) << "%)" << std::endl;
        
        // setupMesh() filled face_normals and face_centers from the undisplaced
        // icosphere, and calculateFaceProperties returns early when both are
        // filled. Clearing them makes it recompute both from the displaced vertices.
        mesh->face_normals.clear();
        mesh->face_centers.clear();
        meshUtils.calculateFaceProperties(false);
        
        // Body name from the DEM file name, Moon if none is recognized
        std::string body_name = "Moon";
        
        std::filesystem::path input_path(input_dem);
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
        
        std::cout << "Generating mesh for body: " << body_name << std::endl;
        // topo_<body>_ico<N>.bin, the same pattern as the property maps
        // hpar_<body>_ico<N>.bin and ti273k_<body>_ico<N>.bin.
        std::string body_lower = body_name;
        std::transform(body_lower.begin(), body_lower.end(), body_lower.begin(),
                       [](unsigned char c){ return std::tolower(c); });
        std::string output_file = output_dir + "/topo_" + body_lower
                                + "_ico" + std::to_string(resolution) + ".bin";

        // The file stores heights in meters, the same values that placed the
        // vertices above, not the stored DEM values.
        std::vector<double> scaled_elevations(vertex_elevations.size());
        for (size_t i = 0; i < vertex_elevations.size(); ++i) {
            scaled_elevations[i] = vertex_elevations[i] * elevation_scale;
            if (elevation_offset != 0.0) scaled_elevations[i] += elevation_offset;
        }

        meshUtils.exportMeshToFile(output_file, mesh, scaled_elevations);
        std::cout << "Saved topographic mesh to " << output_file << std::endl;
    }
    
    std::cout << "\nComplete! Generated elevation-accurate meshes for resolutions " 
              << min_resolution << " to " << max_resolution << std::endl;
    
    return 0;
}

/**
 * @brief Replace values outside the accepted range by the mean of the 5 nearest valid vertices.
 *
 * Distances are straight-line distances between vertex positions. A vertex with
 * no valid vertex anywhere gets default_elevation. Not called by main().
 * @param vertex_elevations Values per vertex, changed in place
 * @param mesh              Mesh whose vertices give the distances
 * @param default_elevation Value used when no valid vertex exists
 */
void fixOutOfRangeElevations(
    std::vector<double>& vertex_elevations,
    const std::shared_ptr<Mesh>& mesh,
    double default_elevation) {
    
    const size_t num_vertices = vertex_elevations.size();
    if (num_vertices == 0) return;
    
    std::vector<size_t> problematic_vertices;
    for (size_t v = 0; v < num_vertices; v++) {
        if (vertex_elevations[v] < MIN_REASONABLE_ELEVATION || 
            vertex_elevations[v] > MAX_REASONABLE_ELEVATION) {
            problematic_vertices.push_back(v);
        }
    }
    
    if (problematic_vertices.empty()) {
        std::cout << "No unreasonable elevation values found." << std::endl;
        return;
    }
    
    std::cout << "Found " << problematic_vertices.size() << " vertices with unreasonable elevation values ("
              << (100.0 * problematic_vertices.size() / num_vertices) << "%)." << std::endl;
    
    int fixed_count = 0;
    
    #pragma omp parallel for reduction(+:fixed_count)
    for (size_t i = 0; i < problematic_vertices.size(); i++) {
        size_t v = problematic_vertices[i];
        
        std::vector<std::pair<size_t, double>> valid_neighbors; // (vertex index, distance)
        
        for (size_t other_v = 0; other_v < num_vertices; other_v++) {
            if (other_v == v || 
                vertex_elevations[other_v] < MIN_REASONABLE_ELEVATION || 
                vertex_elevations[other_v] > MAX_REASONABLE_ELEVATION) {
                continue;
            }
            
            double dx = mesh->vertices[v][0] - mesh->vertices[other_v][0];
            double dy = mesh->vertices[v][1] - mesh->vertices[other_v][1];
            double dz = mesh->vertices[v][2] - mesh->vertices[other_v][2];
            double distance = std::sqrt(dx*dx + dy*dy + dz*dz);
            
            valid_neighbors.push_back({other_v, distance});
        }
        
        std::sort(valid_neighbors.begin(), valid_neighbors.end(),
                 [](const auto& a, const auto& b) { return a.second < b.second; });
        
        const int K = 5;
        double sum_elevation = 0.0;
        int count = 0;
        
        for (size_t j = 0; j < valid_neighbors.size() && j < K; j++) {
            sum_elevation += vertex_elevations[valid_neighbors[j].first];
            count++;
        }
        
        if (count > 0) {
            vertex_elevations[v] = sum_elevation / count;
            fixed_count++;
        } else {
            vertex_elevations[v] = default_elevation;
            fixed_count++;
        }
    }
    
    std::cout << "Fixed " << fixed_count << " vertices with unreasonable elevation values ("
              << (100.0 * fixed_count / problematic_vertices.size()) << "% of problematic vertices)." << std::endl;
    
    int remaining_bad = problematic_vertices.size() - fixed_count;
    if (remaining_bad > 0) {
        std::cout << "Warning: " << remaining_bad << " vertices could not be fixed and were set to default elevation." << std::endl;
    }
}
