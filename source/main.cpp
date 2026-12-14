#include <cstdint>
#include <climits>

#include <filesystem>
#include <iostream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>

#include "graphics_internal.hpp"
#include "application.hpp"

namespace {

constexpr int32_t default_window_width = 1280;
constexpr int32_t default_window_height = 720;

constexpr char default_window_title[] = "Vulkan Starter App";

GLFWwindow* glfw_window;

std::filesystem::path executableDirectory(const char* program_path) {
#ifdef _WIN32
	constexpr DWORD capacity = 32768;
	wchar_t path[capacity];
	const DWORD length = GetModuleFileNameW(nullptr, path, capacity);
	if (length > 0 && length < capacity) {
		return std::filesystem::path(path, path + length).parent_path();
	}
#endif
	return std::filesystem::absolute(program_path).parent_path();
}

} // namespace

int main(int argc, char* argv[]) {
	int status = EXIT_SUCCESS;

	if (!glfwInit()) {
		std::cerr << "Failed to initialize GLFW\n";
		return EXIT_FAILURE;
	}

	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

	glfw_window = glfwCreateWindow(default_window_width, default_window_height,
	                               default_window_title, nullptr, nullptr);
	if (glfw_window == nullptr) {
		status = EXIT_FAILURE;
		goto err_null_window;
	}

	glfwSetFramebufferSizeCallback(glfw_window, [](GLFWwindow*, int width, int height){
		if (width == 0 || height == 0) {
			return;
		}

		graphics::internal::resize(width, height);
	});

	if (ImGui::CreateContext() == nullptr) {
		std::cerr << "Failed to create ImGUI context\n";
		status = EXIT_FAILURE;
		goto err_imgui_init;
	}

	if (!ImGui_ImplGlfw_InitForVulkan(glfw_window, true)) {
		std::cerr << "Failed to initialize ImGUI GLFW backend for Vulkan renderer\n";
		status = EXIT_FAILURE;
		goto err_imgui_glfw_init;
	}

	if (!graphics::internal::initialize(glfw_window)) {
		std::cerr << "Failed to initialize graphics\n";
		status = EXIT_FAILURE;
		goto err_graphics_init;
	}

	if (!application::initialize(executableDirectory(argc > 0 ? argv[0] : "."))) {
		std::cerr << "Failed to initialize application\n";
		status = EXIT_FAILURE;
		goto shutdown_application;
	}

	while (!glfwWindowShouldClose(glfw_window)) {
		const double time = glfwGetTime();

		glfwPollEvents();

		// Окно свёрнуто: рисовать некуда, ждём, пока его развернут
		int framebuffer_width, framebuffer_height;
		glfwGetFramebufferSize(glfw_window, &framebuffer_width, &framebuffer_height);
		if (framebuffer_width == 0 || framebuffer_height == 0) {
			glfwWaitEvents();
			continue;
		}

		// Ждём предыдущий кадр до записи в общие буферы сцены и моделей
		const graphics::internal::FrameData fd = graphics::internal::prepare();
		if (fd.command_buffer == VK_NULL_HANDLE) {
			status = EXIT_FAILURE;
			break;
		}

		ImGui_ImplGlfw_NewFrame();
		ImGui::NewFrame();
		application::update(time);
		ImGui::Render();

		application::render(fd);
		graphics::internal::submitAndPresent();
	}

shutdown_application:
	application::shutdown();
	graphics::internal::shutdown();
err_graphics_init:
	ImGui_ImplGlfw_Shutdown();
err_imgui_glfw_init:
	ImGui::DestroyContext();
err_imgui_init:
	glfwDestroyWindow(glfw_window);
err_null_window:
	glfwTerminate();

	return status;
}
