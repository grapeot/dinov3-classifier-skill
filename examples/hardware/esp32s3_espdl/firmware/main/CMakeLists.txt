# Required build args:
#   -DESPDL_MODEL_FILE=/path/to/model.espdl
#   -DESPDL_MODEL_WIDTH=<width>
#   -DESPDL_MODEL_HEIGHT=<height>

if(NOT DEFINED ESPDL_MODEL_FILE OR "${ESPDL_MODEL_FILE}" STREQUAL "")
    message(FATAL_ERROR "ESPDL_MODEL_FILE is required (path to a target-specific .espdl)")
endif()
if(NOT DEFINED ESPDL_MODEL_WIDTH OR NOT DEFINED ESPDL_MODEL_HEIGHT)
    message(FATAL_ERROR "ESPDL_MODEL_WIDTH and ESPDL_MODEL_HEIGHT are required")
endif()
if(ESPDL_MODEL_WIDTH LESS 1 OR ESPDL_MODEL_HEIGHT LESS 1)
    message(FATAL_ERROR "ESPDL_MODEL_WIDTH and ESPDL_MODEL_HEIGHT must be positive")
endif()

get_filename_component(model_file "${ESPDL_MODEL_FILE}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
if(NOT EXISTS "${model_file}")
    message(FATAL_ERROR "Missing model file: ${model_file}")
endif()

# Stable embedded basename keeps the binary symbol predictable across builds.
set(embedded_model "${CMAKE_CURRENT_BINARY_DIR}/model.espdl")
configure_file("${model_file}" "${embedded_model}" COPYONLY)
file(SHA256 "${model_file}" ESPDL_MODEL_SHA256)

idf_build_get_property(component_targets __COMPONENT_TARGETS)
if("___idf_espressif__esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
elseif("___idf_esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
else()
    message(FATAL_ERROR "esp-dl component not found; check idf_component.yml")
endif()
include(${espdl_dir}/fbs_loader/cmake/utilities.cmake)

idf_component_register(
    SRCS "app_main.cpp"
    REQUIRES esp-dl esp_driver_tsens esp_driver_usb_serial_jtag esp_timer
)

target_compile_definitions(
    ${COMPONENT_LIB} PRIVATE
    ESPDL_MODEL_WIDTH=${ESPDL_MODEL_WIDTH}
    ESPDL_MODEL_HEIGHT=${ESPDL_MODEL_HEIGHT}
    ESPDL_MODEL_SHA256="${ESPDL_MODEL_SHA256}"
)

# idf_build_get_property resets this helper variable in ESP-IDF 5.5.
set(cmake_dir ${espdl_dir}/fbs_loader/cmake)
target_add_aligned_binary_data(${COMPONENT_LIB} "${embedded_model}" BINARY)
