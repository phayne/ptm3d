# Locate the NAIF CSPICE toolkit.
#
# Sets CSPICE_ROOT (the toolkit directory, the one that contains include/ and
# lib/), CSPICE_INCLUDE_DIR, CSPICE_LIBRARY_DIR, CSPICE_LIBRARY and
# CSPICE_LIBRARIES, or stops the configuration with a message that says what
# was searched and why it failed.
#
# Where CSPICE_ROOT comes from, in order:
#   1. -DCSPICE_ROOT=<dir> (kept in CMakeCache.txt, so it is used again on
#      later configures of the same build folder until a new -D replaces it);
#   2. the environment variable CSPICE_ROOT, then CSPICE_DIR;
#   3. the directory found by an earlier successful configure of this build
#      folder (so `cmake --build`, which may re-run the configuration from a
#      shell without the variable, keeps working);
#   4. the first of a few common prefixes that contains the library. Homebrew's
#      `cspice` prefixes are last so that a NAIF toolkit unpacked by hand keeps
#      precedence (`brew install cspice` is then found with no flags).
#
# Only CSPICE_ROOT itself is a user cache entry. The include and library
# directories and the library path are derived again on every configure. They
# used to be cached, so a single configure with an empty or wrong CSPICE_ROOT
# left /lib (or the wrong directory) in CMakeCache.txt, and every later
# configure of that build folder kept searching there even after CSPICE_ROOT
# was corrected.

set(CSPICE_ROOT "" CACHE PATH
    "CSPICE toolkit directory, the one containing include/ and lib/ (empty: use $CSPICE_ROOT, $CSPICE_DIR, then common prefixes)")

set(_PTM_CSPICE_PREFIXES
    "/usr/local/cspice" "/opt/cspice" "$ENV{HOME}/cspice" "$ENV{HOME}/software/cspice"
    "/opt/homebrew/opt/cspice" "/usr/local/opt/cspice")

# NAIF ships lib/cspice.a (no "lib" prefix); find_library matches that file
# name directly, and the renamed libcspice.a also works.
set(_PTM_CSPICE_LIB_FILES "libcspice.a" "cspice.a" "libcspice.so" "libcspice.dylib")

function(_ptm_cspice_has_lib dir out)
    set(_has FALSE)
    foreach(_f ${_PTM_CSPICE_LIB_FILES})
        if(EXISTS "${dir}/${_f}")
            set(_has TRUE)
        endif()
    endforeach()
    set(${out} ${_has} PARENT_SCOPE)
endfunction()

# Up to 8 entries of a directory, for the error message.
function(_ptm_cspice_list dir out)
    file(GLOB _entries RELATIVE "${dir}" "${dir}/*")
    list(SORT _entries)
    list(LENGTH _entries _n)
    if(_n EQUAL 0)
        set(${out} "it is empty" PARENT_SCOPE)
        return()
    endif()
    if(_n GREATER 8)
        list(GET _entries 0 1 2 3 4 5 6 7 _entries)
        list(APPEND _entries "...")
    endif()
    string(REPLACE ";" ", " _entries "${_entries}")
    set(${out} "it contains: ${_entries}" PARENT_SCOPE)
endfunction()

# -- 1. choose CSPICE_ROOT and record where it came from ----------------------
set(_ptm_cspice_root "")
set(_ptm_cspice_source "")
if(NOT CSPICE_ROOT STREQUAL "")
    set(_ptm_cspice_root "${CSPICE_ROOT}")
    set(_ptm_cspice_source "-DCSPICE_ROOT (this command line or CMakeCache.txt)")
    if(NOT "$ENV{CSPICE_ROOT}" STREQUAL "" AND NOT "$ENV{CSPICE_ROOT}" STREQUAL "${CSPICE_ROOT}")
        message(STATUS "CSPICE: ignoring $CSPICE_ROOT=$ENV{CSPICE_ROOT} because -DCSPICE_ROOT=${CSPICE_ROOT} "
                       "takes precedence; pass -DCSPICE_ROOT=<dir> to change it")
    endif()
elseif(NOT "$ENV{CSPICE_ROOT}" STREQUAL "")
    set(_ptm_cspice_root "$ENV{CSPICE_ROOT}")
    set(_ptm_cspice_source "environment variable CSPICE_ROOT")
elseif(NOT "$ENV{CSPICE_DIR}" STREQUAL "")
    set(_ptm_cspice_root "$ENV{CSPICE_DIR}")
    set(_ptm_cspice_source "environment variable CSPICE_DIR")
else()
    if(DEFINED _PTM_CSPICE_ROOT_FOUND AND NOT _PTM_CSPICE_ROOT_FOUND STREQUAL "")
        _ptm_cspice_has_lib("${_PTM_CSPICE_ROOT_FOUND}/lib" _ok)
        if(_ok)
            set(_ptm_cspice_root "${_PTM_CSPICE_ROOT_FOUND}")
            set(_ptm_cspice_source "CMakeCache.txt, found by an earlier configure")
        endif()
    endif()
    if(_ptm_cspice_root STREQUAL "")
        foreach(_cand ${_PTM_CSPICE_PREFIXES})
            _ptm_cspice_has_lib("${_cand}/lib" _ok)
            if(_ok AND _ptm_cspice_root STREQUAL "")
                set(_ptm_cspice_root "${_cand}")
            endif()
        endforeach()
        set(_ptm_cspice_source "default search of common prefixes")
    endif()
endif()

# -- 2. normalize: "~" is not expanded inside quotes; relative paths ----------
set(_ptm_cspice_given "${_ptm_cspice_root}")
if(_ptm_cspice_root MATCHES "^~(/|$)")
    string(REGEX REPLACE "^~" "$ENV{HOME}" _ptm_cspice_root "${_ptm_cspice_root}")
endif()
if(NOT _ptm_cspice_root STREQUAL "" AND NOT IS_ABSOLUTE "${_ptm_cspice_root}")
    get_filename_component(_ptm_cspice_root "${_ptm_cspice_root}" ABSOLUTE
                           BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    message(STATUS "CSPICE: relative CSPICE_ROOT '${_ptm_cspice_given}' taken relative to "
                   "the source directory: ${_ptm_cspice_root}")
endif()
string(REGEX REPLACE "/+$" "" _ptm_cspice_root "${_ptm_cspice_root}")

# -- 3. accept the two common near misses, loudly ----------------------------
if(NOT _ptm_cspice_root STREQUAL "")
    _ptm_cspice_has_lib("${_ptm_cspice_root}/lib" _ok)
    if(NOT _ok)
        _ptm_cspice_has_lib("${_ptm_cspice_root}/cspice/lib" _ok_child)
        get_filename_component(_leaf "${_ptm_cspice_root}" NAME)
        get_filename_component(_parent "${_ptm_cspice_root}" DIRECTORY)
        _ptm_cspice_has_lib("${_ptm_cspice_root}" _ok_self)
        if(_ok_child)
            message(WARNING "CSPICE_ROOT=${_ptm_cspice_root} is the directory that contains the "
                            "toolkit; using ${_ptm_cspice_root}/cspice. Set CSPICE_ROOT to that "
                            "directory to remove this warning.")
            set(_ptm_cspice_root "${_ptm_cspice_root}/cspice")
        elseif(_ok_self AND _leaf STREQUAL "lib")
            message(WARNING "CSPICE_ROOT=${_ptm_cspice_root} is the toolkit's lib/ directory; "
                            "using its parent ${_parent}. Set CSPICE_ROOT to that directory to "
                            "remove this warning.")
            set(_ptm_cspice_root "${_parent}")
        endif()
    endif()
endif()

# -- 4. derive the directories and search (nothing derived is cached) --------
# Only the cache entry exists at this point, so this reads the previous result.
set(_ptm_cspice_old_lib "${CSPICE_LIBRARY}")
# Build folders configured before this file existed cached the derived
# directories; drop them so the values below are the ones used.
foreach(_v CSPICE_INCLUDE_DIR CSPICE_LIBRARY_DIR CSPICE_LIBRARY)
    unset(${_v} CACHE)
endforeach()
set(CSPICE_INCLUDE_DIR "${_ptm_cspice_root}/include")
set(CSPICE_LIBRARY_DIR "${_ptm_cspice_root}/lib")
if(_ptm_cspice_root STREQUAL "")
    set(CSPICE_LIBRARY "CSPICE_LIBRARY-NOTFOUND")
else()
    find_library(CSPICE_LIBRARY NAMES cspice cspice.a PATHS "${CSPICE_LIBRARY_DIR}" NO_DEFAULT_PATH)
endif()

string(CONCAT _ptm_cspice_help
    "\nTo fix:\n"
    "  1. CSPICE_ROOT must be the absolute path of the unpacked toolkit directory, the one\n"
    "     that contains include/ and lib/ (for example $HOME/software/cspice). Pass it as\n"
    "     -DCSPICE_ROOT=/absolute/path/cspice, or `export CSPICE_ROOT=...` in the same shell\n"
    "     (bash/zsh, or `setenv CSPICE_ROOT ...` in csh/tcsh).\n"
    "  2. Check that the toolkit was downloaded and unpacked (INSTALL.md section 3):\n"
    "     ls \"$CSPICE_ROOT/lib/cspice.a\" must list the file. On macOS, `brew install cspice`\n"
    "     also works and is found with no flags.\n"
    "  3. A value given once with -DCSPICE_ROOT is kept in ${CMAKE_BINARY_DIR}/CMakeCache.txt\n"
    "     and used again until a new -DCSPICE_ROOT=... replaces it. Deleting that file (or\n"
    "     the build folder) starts over.\n")

if(NOT CSPICE_LIBRARY)
    set(_ptm_cspice_searched "${CSPICE_LIBRARY_DIR}")
    if(_ptm_cspice_root STREQUAL "")
        set(_ptm_cspice_searched "the common prefixes listed below")
        string(CONCAT _why "No CSPICE_ROOT was given (-DCSPICE_ROOT and the environment "
               "variables CSPICE_ROOT and CSPICE_DIR are empty or not exported), and none of "
               "the common prefixes contains the library:")
        foreach(_cand ${_PTM_CSPICE_PREFIXES})
            string(APPEND _why "\n    ${_cand}/lib")
        endforeach()
    elseif(NOT EXISTS "${_ptm_cspice_root}")
        string(CONCAT _why "The directory ${_ptm_cspice_root} does not exist (was the toolkit "
               "downloaded and unpacked there?).")
    elseif(NOT IS_DIRECTORY "${CSPICE_LIBRARY_DIR}")
        _ptm_cspice_list("${_ptm_cspice_root}" _ls)
        set(_why "${_ptm_cspice_root} exists but has no lib/ subdirectory, and ${_ls}.")
    else()
        _ptm_cspice_list("${CSPICE_LIBRARY_DIR}" _ls)
        set(_why "${CSPICE_LIBRARY_DIR} exists but contains neither cspice.a nor libcspice.a, and ${_ls}.")
    endif()
    message(FATAL_ERROR
        "CSPICE library not found.\n"
        "  CSPICE_ROOT used: '${_ptm_cspice_given}'  (from: ${_ptm_cspice_source})\n"
        "  Directory searched: ${_ptm_cspice_searched}\n"
        "  ${_why}\n" "${_ptm_cspice_help}")
endif()

if(NOT EXISTS "${CSPICE_INCLUDE_DIR}/SpiceUsr.h")
    message(FATAL_ERROR
        "CSPICE headers not found: ${CSPICE_INCLUDE_DIR}/SpiceUsr.h does not exist, although "
        "the library was found at ${CSPICE_LIBRARY}.\n"
        "  CSPICE_ROOT used: '${_ptm_cspice_given}'  (from: ${_ptm_cspice_source})\n"
        "The toolkit directory must contain both include/ and lib/ as unpacked from the NAIF "
        "package.\n" "${_ptm_cspice_help}")
endif()

if(NOT _ptm_cspice_old_lib STREQUAL "" AND NOT _ptm_cspice_old_lib MATCHES "NOTFOUND$"
   AND NOT _ptm_cspice_old_lib STREQUAL "${CSPICE_LIBRARY}")
    message(STATUS "CSPICE: library changed since the last configure: "
                   "${_ptm_cspice_old_lib} -> ${CSPICE_LIBRARY}")
endif()
set(_PTM_CSPICE_ROOT_FOUND "${_ptm_cspice_root}" CACHE INTERNAL "CSPICE_ROOT of the last successful configure")
message(STATUS "Found CSPICE: ${CSPICE_LIBRARY}  (CSPICE_ROOT from ${_ptm_cspice_source})")
set(CSPICE_LIBRARIES ${CSPICE_LIBRARY})
