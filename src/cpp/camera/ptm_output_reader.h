/**
 * @file ptm_output_reader.h
 * @brief Reader of PTM3D output directories for the camera simulator.
 */
#pragma once

#include <string>
#include <vector>
#include <map>
#include <memory>
#include <array>
#include "../mesh/mesh_utils.h"

namespace ptm {

/**
 * @brief Mesh, output times and per-facet fields of one PTM3D run.
 *
 * The directory holds mesh.ply, time_steps.txt and one subdirectory per field
 * (temperature, illumination, direct_solar, primary_reflected) with one binary
 * file per output time.
 */
class PTMOutputReader {
public:
    PTMOutputReader() = default;

    /**
     * @brief Load mesh.ply and time_steps.txt and note which fields exist.
     * @param output_dir  PTM3D output directory
     * @return False if the directory, the mesh or the time steps cannot be read.
     */
    bool loadFromDirectory(const std::string& output_dir);

    /// Load a mesh file, computing facet normals and centers if absent
    bool loadMesh(const std::string& mesh_file);

    /**
     * @brief Read output times, one "ET UTC" pair per line.
     *
     * ET is the ephemeris time [s past J2000]. Empty lines and lines starting
     * with # are skipped. The times must be in increasing order.
     *
     * @param time_file  Path of time_steps.txt
     * @return False if the file cannot be opened or holds no time step.
     */
    bool loadTimeSteps(const std::string& time_file);

    /// Time interpolation of the output fields
    enum class Interpolation { NEAREST, LINEAR };

    /**
     * @brief Per-facet values of a field at ephemeris time et.
     *
     * LINEAR interpolates between the two output times around et, NEAREST takes
     * the closer one. Before the first or after the last output time the end
     * frame is returned unchanged.
     *
     * @param et    Ephemeris time [s past J2000 TDB]
     * @param mode  LINEAR or NEAREST
     * @return Per-facet values, empty if the field is missing or cannot be read.
     */
    ///@{
    std::vector<float> getTemperatureAtET(double et,
                                          Interpolation mode = Interpolation::LINEAR) const;
    std::vector<float> getIlluminationAtET(double et,
                                           Interpolation mode = Interpolation::LINEAR) const;
    std::vector<float> getDirectSolarAtET(double et,
                                          Interpolation mode = Interpolation::LINEAR) const;
    std::vector<float> getPrimaryReflectedAtET(double et,
                                               Interpolation mode = Interpolation::LINEAR) const;
    ///@}

    /// Field values of output step step_index, through the cache
    std::vector<float> loadTimestepData(const std::string& field, int step_index) const;

    // Accessors
    std::shared_ptr<Mesh> getMesh() const { return mesh_; }
    const std::vector<double>& getTimesET() const { return times_et_; }
    const std::vector<std::string>& getTimeStrings() const { return time_strings_; }
    int getNumFaces() const;
    int getNumTimeSteps() const { return static_cast<int>(times_et_.size()); }
    const std::string& outputDir() const { return output_dir_; }

    // Fields present in the output directory
    bool hasTemperature() const { return has_temperature_; }
    bool hasIllumination() const { return has_illumination_; }
    bool hasDirectSolar() const { return has_direct_solar_; }
    bool hasPrimaryReflected() const { return has_primary_reflected_; }

private:
    std::shared_ptr<Mesh> mesh_;
    std::vector<double> times_et_;
    std::vector<std::string> time_strings_;
    std::string output_dir_;

    bool has_temperature_ = false;
    bool has_illumination_ = false;
    bool has_direct_solar_ = false;
    bool has_primary_reflected_ = false;

    // Cache of loaded frames, keyed "field_step". When full, the entry with the
    // lexicographically first key is dropped, which is not the least recently used.
    mutable std::map<std::string, std::vector<float>> cache_;
    static constexpr size_t MAX_CACHE_ENTRIES = 20;
    void evictCache() const;

    // Read one frame file: uint32 count, then count float32 values
    static std::vector<float> readBinaryFile(const std::string& filepath);

    // Path of field/field_<index>.bin for an output step
    std::string buildFilename(const std::string& field, int step_index) const;

    // Indices of the output times at or around et, (i, i) outside the time span
    std::pair<int, int> findBracketingSteps(double et) const;

    // Shared body of the get*AtET() functions
    std::vector<float> getFieldAtET(const std::string& field, double et,
                                    Interpolation mode) const;
};

} // namespace ptm
