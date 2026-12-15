# Лабораторная работа №4. Наложение теней

Основано на коде [vulkan-starter-app](https://github.com/vladeemerr/vulkan-starter-app).

## Сборка

Нужны Vulkan 1.3 с поддержкой Dynamic Rendering, Vulkan SDK и MinGW.

```powershell
cmake --preset mingw-debug -B build-lab4
cmake --build build-lab4 --parallel
```
## Запуск

После сборки откройте `build-lab4/vulkan-starter-app.exe` двойным кликом. Сборка
кладёт папки `shaders` и `textures` рядом с программой.

```powershell
.\build-lab4\vulkan-starter-app.exe
```

Пирамиды отбрасывают тени на пол. Карта глубины строится каждый кадр с точки зрения
направленного света отдельным проходом Dynamic Rendering.

В разделе `Shadows` ползунок `Shadow area width` меняет ширину квадрата
ортографической проекции, а `Depth bias` регулирует сдвиг глубины.
