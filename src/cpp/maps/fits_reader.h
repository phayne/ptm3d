/**
 * @file fits_reader.h
 * @brief Read and write 2-D FITS images of longitude-latitude maps through CFITSIO.
 */
#ifndef FITS_READER_H
#define FITS_READER_H

#include <string>
#include <vector>
#include <memory>

namespace ptm {

/**
 * @brief Size, coordinate bounds and fill value of a map image.
 *
 * As read from the linear WCS keywords, lon_min and lat_min are the coordinates of
 * the center of the first pixel, and lon_max = lon_min + width CDELT1 (likewise
 * for latitude), one pixel step past the center of the last pixel.
 */
struct FITSHeader {
    int width;               // pixels along axis 1 (longitude)
    int height;              // pixels along axis 2 (latitude)
    double lon_min;          // [deg]
    double lon_max;          // [deg]
    double lat_min;          // [deg]
    double lat_max;          // [deg]
    double missing_value;    // value given to undefined pixels
    
    FITSHeader() : width(0), height(0), 
                  lon_min(0.0), lon_max(360.0), 
                  lat_min(-90.0), lat_max(90.0),
                  missing_value(-9999.0) {}
};

/// Reader and writer for 2-D FITS map images.
class FITSReader {
public:
    /**
     * @brief Read the primary 2-D image of a FITS file as doubles.
     *
     * CFITSIO converts any BITPIX to double, applies BSCALE and BZERO, and handles
     * the big-endian byte order of the file. Pixels are returned in file order,
     * axis 1 fastest, so data[0] is the first pixel of the first row (the southern
     * row when CDELT2 > 0). The fill value is taken from the BLANK keyword, else
     * -9999. Undefined pixels (BLANK in integer images, NaN in floating-point
     * images) are set to it.
     *
     * @param filename  Path of the file
     * @param data      Receives width * height values
     * @param header    Receives the size, bounds and fill value
     * @return False on any CFITSIO error or if the image is not 2-D. See getLastError().
     */
    bool read(const std::string& filename, std::vector<double>& data, FITSHeader& header);
    
    /**
     * @brief Write a double image with CRPIX = 1, CRVAL = (lon_min, lat_min),
     *        CDELT = range / size, and the fill value as MISSING.
     *
     * data[0] is written as the first pixel, which FITS readers place at lat_min.
     *
     * @param filename  Output path
     * @param data      width * height values, written from data[0]
     * @param header    Size, bounds [deg] and fill value
     * @return False on a CFITSIO error. See getLastError().
     */
    bool write(const std::string& filename, const std::vector<double>& data, 
              const FITSHeader& header);
    
    /// Message of the last failure.
    std::string getLastError() const { return last_error_; }
    
    /**
     * @brief Map bounds from CRVAL, CDELT and CRPIX of both axes.
     *
     * Without these keywords, or if both ranges are under 1 deg, the map is taken as
     * global: longitude 0 to 360, latitude -90 to 90.
     *
     * @param fptr    Open CFITSIO file (fitsfile*)
     * @param header  Holds the image size on entry, receives the bounds [deg]
     * @return False only if the keywords are missing and the image size is not set.
     */
    bool readWCS(void* fptr, FITSHeader& header);
    /// Read width * height pixels as doubles, undefined pixels set to header.missing_value.
    bool readImageData(void* fptr, std::vector<double>& data, const FITSHeader& header);
    
    /// CFITSIO text for a status code, empty for 0.
    static std::string formatFitsError(int status);

private:
    std::string last_error_;
};

} // namespace ptm

#endif // FITS_READER_H