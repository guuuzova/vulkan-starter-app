# Лабораторная работа №3. Текстурирование

Основано на коде [vulkan-starter-app](https://github.com/vladeemerr/vulkan-starter-app).

## Сборка
```bash
cmake --preset mingw-debug #windows
cmake --build build-debug --parallel
```
## Запуск

После сборки откройте `build-debug/vulkan-starter-app.exe` двойным кликом. Сборка
кладёт папки `shaders` и `textures` рядом с программой.

```powershell
.\build-debug\vulkan-starter-app.exe
```

Обе пирамиды используют фото кота `textures/cat.png` в качестве альбедо. В меню `Objects` можно менять
положение пирамид, добавлять и удалять их, а в меню `Lighting` доступны параметры света.
