#include "application.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

#include <imgui.h>
#include <lodepng.h>

#include "math.hpp"

namespace application {

namespace {

struct Vertex {
	float position[3];
	float normal[3];
	float uv[2];
};

// Треугольная пирамида: вершина сверху (ось y направлена вниз) и основание
// из правильного треугольника в плоскости y = 0.5
const math::Vector3 corners[] = {
	{ +0.000f, -1.0f, +0.0f }, // 0: вершина пирамиды
	{ +0.000f, +0.5f, +1.0f }, // 1: основание, угол 90°
	{ -0.866f, +0.5f, -0.5f }, // 2: основание, угол 210°
	{ +0.866f, +0.5f, -0.5f }, // 3: основание, угол 330°
};

// 4 грани по 3 угла, обход по часовой стрелке, если смотреть снаружи
const uint32_t faces[4][3] = {
	{ 0, 2, 1 }, // боковая грань
	{ 0, 3, 2 }, // боковая грань
	{ 0, 1, 3 }, // боковая грань
	{ 1, 2, 3 }, // основание
};

// У каждой грани свои 3 вершины, потому что нормаль у вершины своя для каждой грани.
// Вершины и индексы заполняются в buildPyramid()
constexpr size_t vertex_count = 4 * 3;
Vertex vertices[vertex_count];
uint32_t indices[vertex_count];

// Общие данные сцены (зеркалит SceneUniforms в шейдере)
// По правилам std140 vec3 выравнивается по 16 байтам, поэтому после каждого vec3
// стоит отступ, а point_light_count занимает 4 свободных байта после ambient_light
struct SceneUniforms {
	float view_projection[16];            // байты 0-63
	float camera_position[3];             // 64-75
	float padding0;
	float directional_light_direction[3]; // 80-91
	float padding1;
	float directional_light_color[3];     // 96-107
	float padding2;
	float ambient_light[3];               // 112-123
	uint32_t point_light_count;           // 124-127
	uint32_t spot_light_count;            // 128-131
};

// Элементы массивов в storage буферах (зеркалят PointLight и SpotLight в шейдере)
// По правилам std430 vec3 тоже выравнивается по 16 байтам
struct PointLightData {
	float position[3]; // 0-11
	float padding0;
	float color[3];    // 16-27
	float padding1;
};

struct SpotLightData {
	float position[3];  // 0-11
	float inner_cutoff; // 12-15
	float color[3];     // 16-27
	float outer_cutoff; // 28-31
	float direction[3]; // 32-43
	float padding;
};

// Данные одной модели (зеркалит ModelUniforms в шейдере, std140)
struct alignas(16) ModelUniforms {
	float model[16];   // 0-63
	float specular[3]; // 64-75
	float alpha;       // 76-79
};

// Один объект на сцене и его параметры из интерфейса
struct Object {
	int id; // постоянный номер объекта для интерфейса

	// Трансформация
	float position[3];
	float rotation[3]; // углы в градусах
	float scale[3];

	// Материал по модели Блинн-Фонга
	float specular[3];      // цвет блика
	float alpha;            // коэффициент блика (чем больше, тем меньше и резче блик)

	// Анимация: движение по восьмёрке вокруг position и вращение
	bool animation_playing;
	float animation_time;    // "время" анимации, идёт только при воспроизведении
	float animation_speed;   // множитель скорости
	float trajectory_radius; // радиус траектории
	float spin_speed;        // скорость вращения вокруг своей оси, градусов в секунду
	float swing_amplitude;   // амплитуда раскачивания вокруг оси Z, градусы
};

// Источники света в интерфейсе
struct PointLight {
	int id;
	float position[3];
	float color[3];
	float intensity;
};

struct SpotLight {
	int id;
	float position[3];
	float direction[3];
	float color[3];
	float intensity;
	float inner_angle; // градусы
	float outer_angle; // градусы
};

// Сколько объектов помещается в динамический uniform буфер
constexpr uint32_t max_objects = 16;

// Сколько источников помещается в storage буферы. Это ограничение только
// размера буфера на стороне процессора, в шейдере длина массивов не задаётся
constexpr uint32_t max_point_lights = 16;
constexpr uint32_t max_spot_lights = 16;

std::vector<Object> objects;
int next_object_id = 1;

std::vector<PointLight> point_lights;
std::vector<SpotLight> spot_lights;
int next_light_id = 1;

// Описания наборов дескрипторов: set = 0 для сцены, set = 1 для модели
VkDescriptorSetLayout vk_scene_set_layout;
VkDescriptorSetLayout vk_model_set_layout;
VkDescriptorPool vk_descriptor_pool;

VkPipelineLayout vk_pipeline_layout;
VkPipeline vk_pipeline;

VkBuffer vk_vertex_buffer;
VmaAllocation vk_vertex_buffer_allocation;

VkBuffer vk_index_buffer;
VmaAllocation vk_index_buffer_allocation;

// Общая текстура и динамический uniform буфер моделей (set = 1)
VkImage vk_texture;
VmaAllocation vk_texture_allocation;
VkImageView vk_texture_view;
VkSampler vk_texture_sampler;
constexpr VkImageSubresourceRange texture_range = {
	.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
	.levelCount = 1,
	.layerCount = 1,
};

VkBuffer vk_model_uniform_buffer;
VmaAllocation vk_model_uniform_buffer_allocation;
std::byte* vk_model_uniform_buffer_memory;
VkDeviceSize model_uniform_stride;
VkDescriptorSet vk_model_descriptor_set;

// Ресурсы сцены: uniform буфер, два storage буфера и набор дескрипторов на них
VkBuffer vk_scene_uniform_buffer;
VmaAllocation vk_scene_uniform_buffer_allocation;
SceneUniforms* vk_scene_uniform_buffer_memory;

VkBuffer vk_point_light_buffer;
VmaAllocation vk_point_light_buffer_allocation;
PointLightData* vk_point_light_buffer_memory;

VkBuffer vk_spot_light_buffer;
VmaAllocation vk_spot_light_buffer_allocation;
SpotLightData* vk_spot_light_buffer_memory;

VkDescriptorSet vk_scene_descriptor_set;

// Камера
float camera_position[3] = { 0.0f, 0.0f, 0.0f };
float camera_pitch = 0.0f; // поворот вокруг оси X в градусах
float camera_yaw = 0.0f;   // поворот вокруг оси Y в градусах

// Параметры проекции камеры
bool use_perspective = true;
float perspective_fov = 60.0f;  // вертикальный угол обзора в градусах
float orthographic_size = 4.0f; // половина высоты видимой области

// Рассеянный свет
float ambient_color[3] = { 1.0f, 1.0f, 1.0f };
float ambient_intensity = 0.1f;

// Направленный источник света
float directional_light_direction[3] = { 0.5f, 1.0f, 1.0f };
float directional_light_color[3] = { 1.0f, 1.0f, 1.0f };
float directional_light_intensity = 0.5f;

double previous_time = 0.0;

float toRadians(float degrees) {
	return degrees * float(M_PI) / 180.0f;
}

// У каждой грани три вершины со своей нормалью и координатами текстуры
void buildPyramid() {
	// Выбираем участок фото, на котором оба глаза попадают внутрь грани
	constexpr float face_uv[3][2] = {
		{ 0.42f, 0.0f },
		{ 0.0f, 0.85f },
		{ 1.0f, 0.85f },
	};

	for (size_t face = 0; face < 4; ++face) {
		const math::Vector3 a = corners[faces[face][0]];
		const math::Vector3 b = corners[faces[face][1]];
		const math::Vector3 c = corners[faces[face][2]];

		// Векторное произведение двух рёбер грани перпендикулярно грани.
		// Порядок множителей выбран так, чтобы нормаль смотрела наружу пирамиды
		const math::Vector3 normal = math::normalize(math::cross(c - a, b - a));

		for (size_t k = 0; k < 3; ++k) {
			const math::Vector3 corner = corners[faces[face][k]];
			Vertex& vertex = vertices[face * 3 + k];

			vertex.position[0] = corner.x;
			vertex.position[1] = corner.y;
			vertex.position[2] = corner.z;

			vertex.normal[0] = normal.x;
			vertex.normal[1] = normal.y;
			vertex.normal[2] = normal.z;

			vertex.uv[0] = face_uv[k][0];
			vertex.uv[1] = face_uv[k][1];

			indices[face * 3 + k] = uint32_t(face * 3 + k);
		}
	}
}

// Объект с настройками по умолчанию в точке (x, y, z)
Object makeObject(float x, float y, float z) {
	Object object = {};

	object.position[0] = x;
	object.position[1] = y;
	object.position[2] = z;

	object.rotation[0] = 20.0f;
	object.rotation[1] = 30.0f;
	object.rotation[2] = 0.0f;

	object.scale[0] = 1.0f;
	object.scale[1] = 1.0f;
	object.scale[2] = 1.0f;

	object.specular[0] = 0.5f;
	object.specular[1] = 0.5f;
	object.specular[2] = 0.5f;

	object.alpha = 32.0f;

	object.animation_playing = false;
	object.animation_time = 0.0f;
	object.animation_speed = 1.0f;
	object.trajectory_radius = 1.0f;
	object.spin_speed = 90.0f;
	object.swing_amplitude = 20.0f;

	return object;
}

// Создаёт буфер в памяти, доступной процессору для записи, и сразу отображает
// её (memory mapping), чтобы данные в буфер можно было копировать через memcpy
template<typename T>
bool createMappedBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                        VkBuffer& buffer, VmaAllocation& allocation, T*& memory) {
	auto& context = graphics::internal::context;

	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
		         VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
		.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
	};

	VmaAllocationInfo mapped_info;
	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &buffer, &allocation, &mapped_info) != VK_SUCCESS) {
		std::cerr << "Failed to create and allocate buffer\n";
		return false;
	}

	memory = static_cast<T*>(mapped_info.pMappedData);
	return true;
}

// Читаем SPIR-V файл, скомпилированный glslc, и создаём из него шейдерный модуль
VkShaderModule loadShaderModule(const std::filesystem::path& path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file.is_open()) {
		std::cerr << "Failed to open shader file " << path << '\n';
		return nullptr;
	}

	const size_t size = file.tellg();
	std::vector<uint32_t> buffer(size / sizeof(uint32_t));

	file.seekg(0);
	file.read(reinterpret_cast<char*>(buffer.data()), size);
	file.close();

	VkShaderModuleCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = buffer.data(),
	};

	VkShaderModule result;
	if (vkCreateShaderModule(graphics::internal::context.device,
	                         &info, nullptr, &result) != VK_SUCCESS) {
		return nullptr;
	}

	return result;
}

bool createPipeline(const std::filesystem::path& app_directory) {
	auto& context = graphics::internal::context;

	const auto shader_directory = app_directory / "shaders";
	VkShaderModule vk_vertex_shader = loadShaderModule(shader_directory / "shader.vert.spv");
	VkShaderModule vk_fragment_shader = loadShaderModule(shader_directory / "shader.frag.spv");
	if (vk_vertex_shader == nullptr || vk_fragment_shader == nullptr) {
		vkDestroyShaderModule(context.device, vk_fragment_shader, nullptr);
		vkDestroyShaderModule(context.device, vk_vertex_shader, nullptr);
		std::cerr << "Failed to load shaders\n";
		return false;
	}

	// Стадии шейдеров: вершинный и фрагментный
	const VkPipelineShaderStageCreateInfo stage_infos[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vk_vertex_shader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = vk_fragment_shader,
			.pName = "main",
		},
	};

	// Input assembler: из какого буфера брать вершины и как разложить их на атрибуты
	const VkVertexInputBindingDescription vertex_bindings[] = {
		{
			.binding = 0,
			.stride = sizeof(Vertex),
			.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
		},
	};

	const VkVertexInputAttributeDescription vertex_attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, normal),
		},
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = offsetof(Vertex, uv),
		},
	};

	const VkPipelineVertexInputStateCreateInfo input_state_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = sizeof(vertex_bindings) / sizeof(vertex_bindings[0]),
		.pVertexBindingDescriptions = vertex_bindings,
		.vertexAttributeDescriptionCount = sizeof(vertex_attributes) / sizeof(vertex_attributes[0]),
		.pVertexAttributeDescriptions = vertex_attributes,
	};

	// Primitive assembler: рисуем треугольники
	const VkPipelineInputAssemblyStateCreateInfo assembly_state_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	// Одна область отрисовки и одна область отрезания, размеры зададим в render
	const VkPipelineViewportStateCreateInfo viewport_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	// Растеризатор
	const VkPipelineRasterizationStateCreateInfo raster_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo sample_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	// Тест глубины
	const VkPipelineDepthStencilStateCreateInfo depth_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = true,
		.depthWriteEnable = true,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	// Смешение цветов: формулу не задаём, просто пишем все компоненты RGBA
	const VkPipelineColorBlendAttachmentState attachment_info{
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
		                  VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT |
		                  VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo blend_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &attachment_info,
	};

	// Динамические параметры: размеры viewport и scissor задаём при записи команд
	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
		.pDynamicStates = dynamic_states,
	};

	// Данные извне: два набора дескрипторов, set = 0 для сцены и set = 1 для модели
	const VkDescriptorSetLayout set_layouts[] = {
		vk_scene_set_layout,
		vk_model_set_layout,
	};

	const VkPipelineLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = sizeof(set_layouts) / sizeof(set_layouts[0]),
		.pSetLayouts = set_layouts,
	};

	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr,
	                           &vk_pipeline_layout) != VK_SUCCESS) {
		vkDestroyShaderModule(context.device, vk_fragment_shader, nullptr);
		vkDestroyShaderModule(context.device, vk_vertex_shader, nullptr);
		std::cerr << "Failed to create pipeline layout\n";
		return false;
	}

	const VkGraphicsPipelineCreateInfo pipeline_info{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = sizeof(stage_infos) / sizeof(stage_infos[0]),
		.pStages = stage_infos,
		.pVertexInputState = &input_state_info,
		.pInputAssemblyState = &assembly_state_info,
		.pViewportState = &viewport_info,
		.pRasterizationState = &raster_info,
		.pMultisampleState = &sample_info,
		.pDepthStencilState = &depth_info,
		.pColorBlendState = &blend_info,
		.pDynamicState = &dynamic_state,
		.layout = vk_pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};

	const bool success = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                               &pipeline_info, nullptr,
	                                               &vk_pipeline) == VK_SUCCESS;

	// Шейдерные модули нужны только на время создания конвейера
	vkDestroyShaderModule(context.device, vk_fragment_shader, nullptr);
	vkDestroyShaderModule(context.device, vk_vertex_shader, nullptr);

	if (!success) {
		std::cerr << "Failed to create graphics pipeline\n";
		return false;
	}

	return true;
}

bool createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                        VkBuffer& buffer, VmaAllocation& allocation) {
	auto& context = graphics::internal::context;
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};

	return vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                       &buffer, &allocation, nullptr) == VK_SUCCESS;
}

bool createTexture(VkExtent3D extent) {
	auto& context = graphics::internal::context;
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_UNORM,
		.extent = extent,
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};

	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
	                   &vk_texture, &vk_texture_allocation, nullptr) != VK_SUCCESS) {
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = vk_texture,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = image_info.format,
		.subresourceRange = texture_range,
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &vk_texture_view) != VK_SUCCESS) {
		return false;
	}

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	};
	return vkCreateSampler(context.device, &sampler_info, nullptr, &vk_texture_sampler) == VK_SUCCESS;
}

// В staging буфере идут подряд вершины, индексы, затем пиксели RGBA8
constexpr VkDeviceSize index_offset = sizeof(vertices);
constexpr VkDeviceSize texture_offset = index_offset + sizeof(indices);

void recordStaticUpload(VkCommandBuffer commands, VkBuffer staging, VkExtent3D extent) {
	const VkBufferCopy vertex_copy = { .size = sizeof(vertices) };
	const VkBufferCopy index_copy = { .srcOffset = index_offset, .size = sizeof(indices) };
	vkCmdCopyBuffer(commands, staging, vk_vertex_buffer, 1, &vertex_copy);
	vkCmdCopyBuffer(commands, staging, vk_index_buffer, 1, &index_copy);

	VkImageMemoryBarrier image_barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = vk_texture,
		.subresourceRange = texture_range,
	};
	vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
	                     0, nullptr, 0, nullptr, 1, &image_barrier);

	const VkBufferImageCopy texture_copy = {
		.bufferOffset = texture_offset,
		.imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1 },
		.imageExtent = extent,
	};
	vkCmdCopyBufferToImage(commands, staging, vk_texture,
	                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &texture_copy);

	// Перед отрисовкой разрешаем чтение геометрии и выборку из текстуры
	const VkMemoryBarrier mesh_barrier = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
	};
	image_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	image_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	image_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	image_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 1, &mesh_barrier, 0, nullptr, 1, &image_barrier);
}

bool uploadStaticResources(const std::vector<unsigned char>& pixels, VkExtent3D extent) {
	auto& context = graphics::internal::context;

	// Временные ресурсы освобождаются после ожидания загрузки или при ошибке
	struct Upload {
		VkBuffer staging = VK_NULL_HANDLE;
		VmaAllocation allocation = VK_NULL_HANDLE;
		VkCommandPool pool = VK_NULL_HANDLE;
		VkFence fence = VK_NULL_HANDLE;

		~Upload() {
			auto& context = graphics::internal::context;
			vkDestroyFence(context.device, fence, nullptr);
			vkDestroyCommandPool(context.device, pool, nullptr);
			vmaDestroyBuffer(context.allocator, staging, allocation);
		}
	} upload;

	std::byte* memory;
	if (!createMappedBuffer(texture_offset + pixels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                        upload.staging, upload.allocation, memory)) {
		return false;
	}
	memcpy(memory, vertices, sizeof(vertices));
	memcpy(memory + index_offset, indices, sizeof(indices));
	memcpy(memory + texture_offset, pixels.data(), pixels.size());

	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &upload.pool) != VK_SUCCESS) {
		return false;
	}

	const VkCommandBufferAllocateInfo command_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = upload.pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	VkCommandBuffer commands;
	if (vkAllocateCommandBuffers(context.device, &command_info, &commands) != VK_SUCCESS) {
		return false;
	}

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	if (vkBeginCommandBuffer(commands, &begin_info) != VK_SUCCESS) {
		return false;
	}
	recordStaticUpload(commands, upload.staging, extent);
	if (vkEndCommandBuffer(commands) != VK_SUCCESS) {
		return false;
	}

	const VkFenceCreateInfo fence_info = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	if (vkCreateFence(context.device, &fence_info, nullptr, &upload.fence) != VK_SUCCESS) {
		return false;
	}
	const VkSubmitInfo submit_info = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &commands,
	};
	if (vkQueueSubmit(context.graphics_queue, 1, &submit_info, upload.fence) != VK_SUCCESS) {
		return false;
	}
	return vkWaitForFences(context.device, 1, &upload.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
}

bool createStaticResources(const std::filesystem::path& app_directory) {
	const auto texture_path = app_directory / "textures" / "cat.png";
	std::ifstream texture_file(texture_path, std::ios::binary);
	if (!texture_file) {
		std::cerr << "Failed to open " << texture_path << '\n';
		return false;
	}
	const std::vector<unsigned char> png_data{
		std::istreambuf_iterator<char>{texture_file},
		std::istreambuf_iterator<char>{},
	};
	std::vector<unsigned char> pixels;
	unsigned width, height;
	const unsigned error = lodepng::decode(pixels, width, height, png_data);
	if (error != 0) {
		std::cerr << "Failed to load " << texture_path << ": " << lodepng_error_text(error) << '\n';
		return false;
	}

	buildPyramid();
	const VkExtent3D extent = { width, height, 1 };
	if (!createDeviceBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                        vk_vertex_buffer, vk_vertex_buffer_allocation) ||
	    !createDeviceBuffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                        vk_index_buffer, vk_index_buffer_allocation) ||
	    !createTexture(extent) ||
	    !uploadStaticResources(pixels, extent)) {
		std::cerr << "Failed to create or upload geometry and texture\n";
		return false;
	}
	return true;
}

// Описания двух наборов дескрипторов
bool createDescriptorSetLayouts() {
	auto& context = graphics::internal::context;

	// set = 0: данные сцены
	const VkDescriptorSetLayoutBinding scene_bindings[] = {
		{
			// binding = 0: uniform буфер SceneUniforms
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			// binding = 1: storage буфер с массивом точечных источников
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			// binding = 2: storage буфер с массивом прожекторных источников
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo scene_set_layout = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = sizeof(scene_bindings) / sizeof(scene_bindings[0]),
		.pBindings = scene_bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &scene_set_layout, nullptr,
	                                &vk_scene_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create scene descriptor set layout\n";
		return false;
	}

	// set = 1: динамический буфер моделей и общая текстура
	const VkDescriptorSetLayoutBinding model_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo model_set_layout = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = sizeof(model_bindings) / sizeof(model_bindings[0]),
		.pBindings = model_bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &model_set_layout, nullptr,
	                                &vk_model_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create model descriptor set layout\n";
		return false;
	}

	return true;
}

// Пул выделяет один набор сцены и один общий набор моделей
bool createDescriptorPool() {
	auto& context = graphics::internal::context;

	const VkDescriptorPoolSize descriptor_pool_sizes[] = {
		{
			.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
		},
		{
			.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 2,
		},
		{
			.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
		},
		{
			.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
		},
	};

	const VkDescriptorPoolCreateInfo descriptor_pool = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 2,
		.poolSizeCount = sizeof(descriptor_pool_sizes) / sizeof(descriptor_pool_sizes[0]),
		.pPoolSizes = descriptor_pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &descriptor_pool, nullptr,
	                           &vk_descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		return false;
	}

	return true;
}

// Буферы сцены и набор дескрипторов set = 0, который на них указывает
bool createSceneResources() {
	auto& context = graphics::internal::context;

	if (!createMappedBuffer((sizeof(SceneUniforms) + 0xf) & ~0xf, // выравниваем до 16 байт
	                        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                        vk_scene_uniform_buffer, vk_scene_uniform_buffer_allocation,
	                        vk_scene_uniform_buffer_memory)) {
		return false;
	}

	if (!createMappedBuffer(sizeof(PointLightData) * max_point_lights,
	                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                        vk_point_light_buffer, vk_point_light_buffer_allocation,
	                        vk_point_light_buffer_memory)) {
		return false;
	}

	if (!createMappedBuffer(sizeof(SpotLightData) * max_spot_lights,
	                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                        vk_spot_light_buffer, vk_spot_light_buffer_allocation,
	                        vk_spot_light_buffer_memory)) {
		return false;
	}

	const VkDescriptorSetAllocateInfo descriptor_set = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = vk_descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &vk_scene_set_layout,
	};

	if (vkAllocateDescriptorSets(context.device, &descriptor_set,
	                             &vk_scene_descriptor_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate scene descriptor set\n";
		return false;
	}

	const VkDescriptorBufferInfo scene_uniform_buffer_descriptor = {
		.buffer = vk_scene_uniform_buffer,
		.offset = 0,
		.range = sizeof(SceneUniforms),
	};

	const VkDescriptorBufferInfo point_light_buffer_descriptor = {
		.buffer = vk_point_light_buffer,
		.offset = 0,
		.range = VK_WHOLE_SIZE,
	};

	const VkDescriptorBufferInfo spot_light_buffer_descriptor = {
		.buffer = vk_spot_light_buffer,
		.offset = 0,
		.range = VK_WHOLE_SIZE,
	};

	const VkWriteDescriptorSet descriptor_writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = vk_scene_descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &scene_uniform_buffer_descriptor,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = vk_scene_descriptor_set,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &point_light_buffer_descriptor,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = vk_scene_descriptor_set,
			.dstBinding = 2,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &spot_light_buffer_descriptor,
		},
	};

	vkUpdateDescriptorSets(context.device, sizeof(descriptor_writes) / sizeof(descriptor_writes[0]),
	                       descriptor_writes, 0, nullptr);

	return true;
}

bool createModelResources() {
	auto& context = graphics::internal::context;

	// Шаг между структурами округляем вверх до выравнивания, заданного устройством
	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
	model_uniform_stride = (sizeof(ModelUniforms) + alignment - 1) & ~(alignment - 1);

	if (!createMappedBuffer(model_uniform_stride * max_objects,
	                        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                        vk_model_uniform_buffer, vk_model_uniform_buffer_allocation,
	                        vk_model_uniform_buffer_memory)) {
		return false;
	}

	const VkDescriptorSetAllocateInfo descriptor_set = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = vk_descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &vk_model_set_layout,
	};

	if (vkAllocateDescriptorSets(context.device, &descriptor_set,
	                             &vk_model_descriptor_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate model descriptor set\n";
		return false;
	}

	const VkDescriptorBufferInfo uniform_buffer_descriptor = {
		.buffer = vk_model_uniform_buffer,
		.offset = 0,
		.range = sizeof(ModelUniforms),
	};
	const VkDescriptorImageInfo texture_descriptor = {
		.sampler = vk_texture_sampler,
		.imageView = vk_texture_view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};

	const VkWriteDescriptorSet descriptor_writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = vk_model_descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &uniform_buffer_descriptor,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = vk_model_descriptor_set,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &texture_descriptor,
		},
	};

	vkUpdateDescriptorSets(context.device, sizeof(descriptor_writes) / sizeof(descriptor_writes[0]),
	                       descriptor_writes, 0, nullptr);

	return true;
}

void addObject(Object object) {
	object.id = next_object_id++;
	objects.push_back(object);
}

void addPointLight(float x, float y, float z, float r, float g, float b, float intensity) {
	if (point_lights.size() < max_point_lights) {
		point_lights.push_back({ next_light_id++, { x, y, z }, { r, g, b }, intensity });
	}
}

void addSpotLight(float x, float y, float z, float dx, float dy, float dz,
                  float r, float g, float b, float intensity,
                  float inner_angle, float outer_angle) {
	if (spot_lights.size() < max_spot_lights) {
		spot_lights.push_back({ next_light_id++, { x, y, z }, { dx, dy, dz }, { r, g, b },
		                        intensity, inner_angle, outer_angle });
	}
}

// Интерфейс настроек одного объекта
// Возвращает false, если пользователь нажал "Remove"
bool objectInterface(Object& object) {
	ImGui::SeparatorText("Transform");
	ImGui::DragFloat3("Position", object.position, 0.01f);
	ImGui::SliderFloat3("Rotation (deg)", object.rotation, -180.0f, 180.0f);
	ImGui::DragFloat3("Scale", object.scale, 0.01f, 0.1f, 5.0f);

	ImGui::SeparatorText("Material");
	ImGui::ColorEdit3("Specular", object.specular);
	ImGui::SliderFloat("Shininess", &object.alpha, 1.0f, 256.0f, "%.0f",
	                   ImGuiSliderFlags_Logarithmic);

	ImGui::SeparatorText("Animation");
	if (ImGui::Button(object.animation_playing ? "Pause" : "Play")) {
		object.animation_playing = !object.animation_playing;
	}
	ImGui::SameLine();
	if (ImGui::Button("Restart")) {
		object.animation_time = 0.0f;
	}

	ImGui::SliderFloat("Speed", &object.animation_speed, 0.0f, 5.0f);
	ImGui::SliderFloat("Radius", &object.trajectory_radius, 0.0f, 3.0f);
	ImGui::SliderFloat("Spin (deg/s)", &object.spin_speed, -360.0f, 360.0f);
	ImGui::SliderFloat("Swing (deg)", &object.swing_amplitude, 0.0f, 90.0f);

	ImGui::Separator();
	return !ImGui::Button("Remove");
}

// Интерфейс настроек точечного источника
// Возвращает false, если пользователь нажал "Remove"
bool pointLightInterface(PointLight& light) {
	ImGui::DragFloat3("Position", light.position, 0.01f);
	ImGui::ColorEdit3("Color", light.color);
	ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 50.0f);

	return !ImGui::Button("Remove");
}

// Интерфейс настроек прожекторного источника
// Возвращает false, если пользователь нажал "Remove"
bool spotLightInterface(SpotLight& light) {
	ImGui::DragFloat3("Position", light.position, 0.01f);
	ImGui::DragFloat3("Direction", light.direction, 0.01f);
	ImGui::ColorEdit3("Color", light.color);
	ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 50.0f);
	ImGui::SliderFloat("Inner angle (deg)", &light.inner_angle, 0.0f, 89.0f);
	ImGui::SliderFloat("Outer angle (deg)", &light.outer_angle, 0.0f, 89.0f);

	// Внешний угол не может быть меньше внутреннего
	if (light.outer_angle < light.inner_angle) {
		light.outer_angle = light.inner_angle;
	}

	return !ImGui::Button("Remove");
}

// Матрица модели объекта с учётом анимации
math::Matrix4 objectModelMatrix(const Object& object) {
	// Смещение по траектории-восьмёрке (кривая Лиссажу) и углы анимации
	const float t = object.animation_time;
	const float r = object.trajectory_radius;
	const float offset_x = r * std::sin(t);
	const float offset_y = r * 0.5f * std::sin(2.0f * t);
	const float offset_z = r * 0.5f * (std::cos(t) - 1.0f); // при t = 0 смещение 0

	const float spin_angle = object.spin_speed * t;
	const float swing_angle = object.swing_amplitude * std::sin(2.0f * t);

	// Сначала растяжение, затем повороты вокруг осей, затем перемещение
	// (матрицы применяются справа налево)
	// К значениям из интерфейса добавляется смещение и поворот от анимации
	return math::Matrix4::translation({ object.position[0] + offset_x,
	                                    object.position[1] + offset_y,
	                                    object.position[2] + offset_z }) *
	       math::Matrix4::rotationZ(toRadians(object.rotation[2] + swing_angle)) *
	       math::Matrix4::rotationY(toRadians(object.rotation[1] + spin_angle)) *
	       math::Matrix4::rotationX(toRadians(object.rotation[0])) *
	       math::Matrix4::scale({ object.scale[0], object.scale[1], object.scale[2] });
}

// Матрица вида (лекция 4, слайды 7-10)
// Камера ставится в мир матрицей C = T(position) * Ry(yaw) * Rx(pitch).
// Матрица вида - обратная ей: V = C^-1 = Rx(-pitch) * Ry(-yaw) * T(-position),
// потому что (ABC)^-1 = C^-1 B^-1 A^-1, обратный поворот - поворот на минус угол,
// а обратное перемещение - перемещение на минус вектор
math::Matrix4 viewMatrix() {
	return math::Matrix4::rotationX(toRadians(-camera_pitch)) *
	       math::Matrix4::rotationY(toRadians(-camera_yaw)) *
	       math::Matrix4::translation({ -camera_position[0],
	                                    -camera_position[1],
	                                    -camera_position[2] });
}

} // namespace

bool initialize(const std::filesystem::path& app_directory) {
	// Описания наборов дескрипторов нужны конвейеру, поэтому создаём их первыми
	if (!createDescriptorSetLayouts()) {
		return false;
	}

	if (!createPipeline(app_directory)) {
		return false;
	}

	if (!createStaticResources(app_directory)) {
		return false;
	}

	if (!createDescriptorPool()) {
		return false;
	}

	if (!createSceneResources() || !createModelResources()) {
		return false;
	}

	// При запуске на сцене две пирамиды
	addObject(makeObject(-1.5f, 0.0f, 6.0f));
	addObject(makeObject( 1.5f, 0.0f, 6.0f));

	// Один точечный источник перед пирамидами и один прожектор,
	// который светит сверху-спереди на правую пирамиду
	addPointLight(0.0f, -1.5f, 4.5f, 1.0f, 0.6f, 0.2f, 4.0f);
	addSpotLight(1.5f, -2.0f, 3.0f, 0.0f, 0.6f, 1.0f, 0.4f, 0.6f, 1.0f, 10.0f, 10.0f, 20.0f);

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	objects.clear();

	// Оба набора уничтожаются вместе с пулом
	vkDestroyDescriptorPool(context.device, vk_descriptor_pool, nullptr);

	vkDestroySampler(context.device, vk_texture_sampler, nullptr);
	vkDestroyImageView(context.device, vk_texture_view, nullptr);
	vmaDestroyImage(context.allocator, vk_texture, vk_texture_allocation);
	vmaDestroyBuffer(context.allocator, vk_model_uniform_buffer, vk_model_uniform_buffer_allocation);
	vmaDestroyBuffer(context.allocator, vk_spot_light_buffer, vk_spot_light_buffer_allocation);
	vmaDestroyBuffer(context.allocator, vk_point_light_buffer, vk_point_light_buffer_allocation);
	vmaDestroyBuffer(context.allocator, vk_scene_uniform_buffer, vk_scene_uniform_buffer_allocation);
	vmaDestroyBuffer(context.allocator, vk_index_buffer, vk_index_buffer_allocation);
	vmaDestroyBuffer(context.allocator, vk_vertex_buffer, vk_vertex_buffer_allocation);

	vkDestroyPipeline(context.device, vk_pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, vk_pipeline_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, vk_model_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, vk_scene_set_layout, nullptr);
}

void update(double time) {
	// Сколько секунд прошло с прошлого кадра
	const float delta_time = float(time - previous_time);
	previous_time = time;

	for (Object& object : objects) {
		if (object.animation_playing) {
			object.animation_time += delta_time * object.animation_speed;
		}
	}

	// Интерфейс
	// Окно подстраивает высоту под содержимое, но не выше 650 пикселей
	ImGui::SetNextWindowSizeConstraints(ImVec2(400, 0), ImVec2(400, 650));
	ImGui::Begin("Scene", nullptr, ImGuiWindowFlags_AlwaysAutoResize);

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position", camera_position, 0.01f);
		ImGui::SliderFloat("Pitch (deg)", &camera_pitch, -89.0f, 89.0f);
		ImGui::SliderFloat("Yaw (deg)", &camera_yaw, -180.0f, 180.0f);

		if (ImGui::RadioButton("Perspective", use_perspective)) {
			use_perspective = true;
		}
		ImGui::SameLine();
		if (ImGui::RadioButton("Orthographic", !use_perspective)) {
			use_perspective = false;
		}

		if (use_perspective) {
			ImGui::SliderFloat("FOV (deg)", &perspective_fov, 10.0f, 120.0f);
		} else {
			ImGui::SliderFloat("Size", &orthographic_size, 0.5f, 10.0f);
		}
	}

	if (ImGui::CollapsingHeader("Lighting")) {
		// PushID отделяет одинаковые подписи ("Color", "Intensity", ...) в разных разделах
		ImGui::PushID("Ambient");
		ImGui::SeparatorText("Ambient light");
		ImGui::ColorEdit3("Color", ambient_color);
		ImGui::SliderFloat("Intensity", &ambient_intensity, 0.0f, 1.0f);
		ImGui::PopID();

		ImGui::PushID("Directional");
		ImGui::SeparatorText("Directional light");
		ImGui::DragFloat3("Direction", directional_light_direction, 0.01f);
		ImGui::ColorEdit3("Color", directional_light_color);
		ImGui::SliderFloat("Intensity", &directional_light_intensity, 0.0f, 5.0f);
		ImGui::PopID();

		// Удалять источник прямо внутри цикла нельзя (сдвинутся индексы),
		// поэтому запоминаем, какой удалить, и удаляем после цикла
		ImGui::PushID("Point");
		ImGui::SeparatorText("Point lights");
		ImGui::Text("Point lights: %d / %d", int(point_lights.size()), int(max_point_lights));

		ImGui::BeginDisabled(point_lights.size() >= max_point_lights);
		if (ImGui::Button("Add point light")) {
			addPointLight(0.0f, -1.5f, 4.0f, 1.0f, 1.0f, 1.0f, 4.0f);
		}
		ImGui::EndDisabled();

		int remove_point_index = -1;
		for (size_t i = 0; i < point_lights.size(); ++i) {
			ImGui::PushID(point_lights[i].id);
			if (ImGui::TreeNode("Light", "Point light %d", point_lights[i].id)) {
				if (!pointLightInterface(point_lights[i])) {
					remove_point_index = int(i);
				}
				ImGui::TreePop();
			}
			ImGui::PopID();
		}

		if (remove_point_index >= 0) {
			point_lights.erase(point_lights.begin() + remove_point_index);
		}
		ImGui::PopID();

		ImGui::PushID("Spot");
		ImGui::SeparatorText("Spot lights");
		ImGui::Text("Spot lights: %d / %d", int(spot_lights.size()), int(max_spot_lights));

		ImGui::BeginDisabled(spot_lights.size() >= max_spot_lights);
		if (ImGui::Button("Add spot light")) {
			addSpotLight(0.0f, -2.0f, 3.0f, 0.0f, 0.6f, 1.0f, 1.0f, 1.0f, 1.0f,
			             15.0f, 10.0f, 20.0f);
		}
		ImGui::EndDisabled();

		int remove_spot_index = -1;
		for (size_t i = 0; i < spot_lights.size(); ++i) {
			ImGui::PushID(spot_lights[i].id);
			if (ImGui::TreeNode("Light", "Spot light %d", spot_lights[i].id)) {
				if (!spotLightInterface(spot_lights[i])) {
					remove_spot_index = int(i);
				}
				ImGui::TreePop();
			}
			ImGui::PopID();
		}

		if (remove_spot_index >= 0) {
			spot_lights.erase(spot_lights.begin() + remove_spot_index);
		}
		ImGui::PopID();
	}

	if (ImGui::CollapsingHeader("Objects")) {
		ImGui::Text("Objects: %d / %d", int(objects.size()), int(max_objects));

		// Новый объект появляется в центре сцены, ближе к камере
		ImGui::BeginDisabled(objects.size() >= max_objects);
		if (ImGui::Button("Add pyramid")) {
			addObject(makeObject(0.0f, 0.0f, 4.0f));
		}
		ImGui::EndDisabled();

		int remove_index = -1;

		for (size_t i = 0; i < objects.size(); ++i) {
			// У всех объектов одинаковые подписи элементов ("Position", "Specular", ...),
			// PushID с номером объекта делает их уникальными для ImGui
			ImGui::PushID(objects[i].id);
			if (ImGui::TreeNode("Pyramid", "Pyramid %d", objects[i].id)) {
				if (!objectInterface(objects[i])) {
					remove_index = int(i);
				}
				ImGui::TreePop();
			}
			ImGui::PopID();
		}

		if (remove_index >= 0) {
			objects.erase(objects.begin() + remove_index);
		}
	}

	ImGui::End();

	// Матрица проекции
	auto& context = graphics::internal::context;

	const float aspect = float(context.swapchain_extent.width) /
	                     float(context.swapchain_extent.height);

	math::Matrix4 projection;
	if (use_perspective) {
		projection = math::Matrix4::perspective(toRadians(perspective_fov), aspect,
		                                        0.1f, 100.0f);
	} else {
		// Видимая область: по высоте [-size, size], по ширине с учётом пропорций окна
		const float h = orthographic_size;
		const float w = orthographic_size * aspect;
		projection = math::Matrix4::orthographic(-w, w, -h, h, 0.1f, 100.0f);
	}

	// Общие данные сцены. Цвет каждого источника умножается на его интенсивность
	SceneUniforms& scene = *vk_scene_uniform_buffer_memory;

	const math::Matrix4 view_projection = projection * viewMatrix();
	memcpy(scene.view_projection, view_projection.elements, sizeof(view_projection));

	for (int i = 0; i < 3; ++i) {
		scene.camera_position[i] = camera_position[i];
		scene.directional_light_direction[i] = directional_light_direction[i];
		scene.directional_light_color[i] = directional_light_color[i] * directional_light_intensity;
		scene.ambient_light[i] = ambient_color[i] * ambient_intensity;
	}

	scene.point_light_count = uint32_t(point_lights.size());
	scene.spot_light_count = uint32_t(spot_lights.size());

	// Массивы источников в storage буферах
	for (size_t i = 0; i < point_lights.size(); ++i) {
		const PointLight& light = point_lights[i];
		PointLightData& data = vk_point_light_buffer_memory[i];

		for (int k = 0; k < 3; ++k) {
			data.position[k] = light.position[k];
			data.color[k] = light.color[k] * light.intensity;
		}
	}

	for (size_t i = 0; i < spot_lights.size(); ++i) {
		const SpotLight& light = spot_lights[i];
		SpotLightData& data = vk_spot_light_buffer_memory[i];

		for (int k = 0; k < 3; ++k) {
			data.position[k] = light.position[k];
			data.direction[k] = light.direction[k];
			data.color[k] = light.color[k] * light.intensity;
		}

		// В шейдер передаём косинусы углов, чтобы сравнивать их со скалярным произведением
		data.inner_cutoff = std::cos(toRadians(light.inner_angle));
		data.outer_cutoff = std::cos(toRadians(light.outer_angle));
	}

	// Пишем матрицы и материалы по выровненным смещениям в общем буфере
	for (size_t i = 0; i < objects.size(); ++i) {
		const Object& object = objects[i];
		const math::Matrix4 model_matrix = objectModelMatrix(object);
		ModelUniforms model;
		memcpy(model.model, model_matrix.elements, sizeof(model.model));
		memcpy(model.specular, object.specular, sizeof(model.specular));
		model.alpha = object.alpha;
		memcpy(vk_model_uniform_buffer_memory + i * model_uniform_stride, &model, sizeof(model));
	}
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	vkResetCommandBuffer(fd.command_buffer, 0);

	const VkCommandBufferBeginInfo command_buffer_begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	vkBeginCommandBuffer(fd.command_buffer, &command_buffer_begin);

	const VkClearValue clear_values[] = {
		{ .color = { .float32 = { 0.1f, 0.1f, 0.2f, 1.0f } } },
		{ .depthStencil = { 1.0f, 0 } },
	};

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = sizeof(clear_values) / sizeof(clear_values[0]),
		.pClearValues = clear_values,
	};

	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	const VkViewport viewport = {
		.x = 0, .y = 0,
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0, .maxDepth = 1,
	};

	const VkRect2D scissor = { .extent = context.swapchain_extent };

	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	const VkDeviceSize vertex_buffer_offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vk_vertex_buffer, &vertex_buffer_offset);
	vkCmdBindIndexBuffer(fd.command_buffer, vk_index_buffer, 0, VK_INDEX_TYPE_UINT32);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_pipeline);

	// Набор сцены (set = 0) общий для всех объектов: привязываем один раз
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
	                        vk_pipeline_layout, 0, 1, &vk_scene_descriptor_set,
	                        0, nullptr);

	// Набор моделей (set = 1) общий, для каждой пирамиды меняется смещение
	for (size_t i = 0; i < objects.size(); ++i) {
		const uint32_t dynamic_offset = uint32_t(i * model_uniform_stride);
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        vk_pipeline_layout, 1, 1, &vk_model_descriptor_set,
		                        1, &dynamic_offset);

		// Рисуем пирамиду по индексам: 12 индексов = 4 треугольника
		vkCmdDrawIndexed(fd.command_buffer, uint32_t(vertex_count), 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(fd.command_buffer);

	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
