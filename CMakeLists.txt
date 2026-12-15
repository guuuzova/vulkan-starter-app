cmake_minimum_required(VERSION 3.20)
include(FetchContent)

project(vulkan-starter-app LANGUAGES C CXX)

add_executable(${PROJECT_NAME} source/main.cpp source/graphics_internal.cpp source/application.cpp)

if(LINUX)
	target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
elseif(APPLE)
	target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
elseif(WIN32)
	if(MSVC)
		target_compile_options(${PROJECT_NAME} PRIVATE /W4 /wd4201)
		target_link_options(${PROJECT_NAME} PRIVATE /subsystem:windows /entry:mainCRTStartup)
	else()
		target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
		target_link_options(${PROJECT_NAME} PRIVATE -mwindows)
	endif()
	target_compile_definitions(${PROJECT_NAME} PRIVATE -D_USE_MATH_DEFINES)
else()
	message(FATAL_ERROR "${CMAKE_SYSTEM_NAME} is not supported")
endif()

set_target_properties(${PROJECT_NAME} PROPERTIES CXX_STANDARD_REQUIRED TRUE CXX_STANDARD 20)

FetchContent_Declare(
	glfw
	GIT_REPOSITORY https://github.com/glfw/glfw.git
	GIT_TAG 3.5.1
)

FetchContent_Declare(
	vk-bootstrap
	GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git
	GIT_TAG v1.4.321
)

FetchContent_Declare(
	VulkanMemoryAllocator
	GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
	GIT_TAG v3.4.0
)

FetchContent_Declare(
	imgui
	GIT_REPOSITORY https://github.com/ocornut/imgui.git
	GIT_TAG v1.92.9
)

FetchContent_Declare(
	lodepng
	GIT_REPOSITORY https://github.com/lvandeve/lodepng.git
	GIT_TAG 95678a980e3f3d5633fa4a58a8d3e7b3854d64ee
)

find_package(Vulkan REQUIRED)

set(GLFW_LIBRARY_TYPE STATIC)
set(GLFW_BUILD_EXAMPLES OFF)
set(GLFW_BUILD_TESTS OFF)
set(GLFW_BUILD_DOCS OFF)

FetchContent_MakeAvailable(
	glfw
	vk-bootstrap
	VulkanMemoryAllocator
	imgui
	lodepng
)

target_link_libraries(${PROJECT_NAME} PRIVATE
	glfw
	Vulkan::Vulkan
	vk-bootstrap::vk-bootstrap
	GPUOpen::VulkanMemoryAllocator
)

target_include_directories(${PROJECT_NAME} PRIVATE ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends ${lodepng_SOURCE_DIR})
target_sources(${PROJECT_NAME} PRIVATE
	${lodepng_SOURCE_DIR}/lodepng.cpp
	${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
	${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
	${imgui_SOURCE_DIR}/imgui.cpp
	${imgui_SOURCE_DIR}/imgui_draw.cpp
	${imgui_SOURCE_DIR}/imgui_tables.cpp
	${imgui_SOURCE_DIR}/imgui_widgets.cpp
	${imgui_SOURCE_DIR}/imgui_demo.cpp
)

# Compile shaders in the build directory and put runtime assets beside the executable.
find_program(GLSLC_FOUND NAMES glslc HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
set(SHADER_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/compiled-shaders")
file(MAKE_DIRECTORY "${SHADER_BINARY_DIR}")

foreach(SHADER_FILE IN ITEMS shader.vert shader.frag shadow.vert)
	set(SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER_FILE}")
	set(SHADER_BINARY "${SHADER_BINARY_DIR}/${SHADER_FILE}.spv")
	add_custom_command(
		OUTPUT "${SHADER_BINARY}"
		COMMAND "${GLSLC_FOUND}" "${SHADER_SOURCE}" -o "${SHADER_BINARY}"
		DEPENDS "${SHADER_SOURCE}"
		COMMENT "Compiling ${SHADER_FILE} shader"
		VERBATIM
	)
	list(APPEND SHADER_BINARIES "${SHADER_BINARY}")
endforeach()

set(TEXTURE_FILE "${CMAKE_CURRENT_SOURCE_DIR}/textures/cat.png")
set(APP_DIRECTORY "$<TARGET_FILE_DIR:${PROJECT_NAME}>")
add_custom_target(runtime_assets
	COMMAND ${CMAKE_COMMAND} -E make_directory "${APP_DIRECTORY}/shaders" "${APP_DIRECTORY}/textures"
	COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SHADER_BINARIES} "${APP_DIRECTORY}/shaders"
	COMMAND ${CMAKE_COMMAND} -E copy_if_different "${TEXTURE_FILE}" "${APP_DIRECTORY}/textures"
	DEPENDS ${SHADER_BINARIES} "${TEXTURE_FILE}"
	VERBATIM
)
add_dependencies(${PROJECT_NAME} runtime_assets)
