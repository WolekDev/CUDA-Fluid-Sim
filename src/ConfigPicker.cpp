#include "ConfigPicker.hpp"

#include <glad/glad.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

namespace {

struct DirEntry {
    std::string label;
    std::filesystem::path path;
    bool is_dir = false;
};

std::string lower(std::string text) {
    for (char& character : text)
        character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    return text;
}

bool isJsonFile(const std::filesystem::path& path) {
    return lower(path.extension().string()) == ".json";
}

bool hiddenName(const std::filesystem::path& path) {
    const std::string name = path.filename().string();
    return !name.empty() && name[0] == '.';
}

std::vector<DirEntry> listDirectory(const std::filesystem::path& directory,
                                    std::string& error) {
    std::vector<DirEntry> directories;
    std::vector<DirEntry> files;
    error.clear();
    try {
        for (const std::filesystem::directory_entry& entry :
             std::filesystem::directory_iterator(directory)) {
            if (hiddenName(entry.path()))
                continue;
            std::error_code status_error;
            if (entry.is_directory(status_error)) {
                directories.push_back(
                    {entry.path().filename().string() + "/", entry.path(), true});
            } else if (!status_error && entry.is_regular_file(status_error) &&
                       isJsonFile(entry.path())) {
                files.push_back({entry.path().filename().string(), entry.path(), false});
            }
        }
    } catch (const std::exception& failure) {
        error = failure.what();
    }

    const auto by_name = [](const DirEntry& left, const DirEntry& right) {
        return lower(left.label) < lower(right.label);
    };
    std::sort(directories.begin(), directories.end(), by_name);
    std::sort(files.begin(), files.end(), by_name);
    directories.insert(directories.end(), files.begin(), files.end());
    return directories;
}

struct PickerWindow {
    GLFWwindow* window = nullptr;
    bool glfw_ready = false;
    bool imgui_ready = false;

    ~PickerWindow() {
        if (imgui_ready) {
            ImGui_ImplOpenGL3_Shutdown();
            ImGui_ImplGlfw_Shutdown();
            ImGui::DestroyContext();
        }
        if (window != nullptr)
            glfwDestroyWindow(window);
        if (glfw_ready)
            glfwTerminate();
    }
};

} // namespace

std::string pickConfigFile(bool (*should_quit)()) {
    PickerWindow picker;
    glfwSetErrorCallback([](int error, const char* description) {
        std::cerr << "GLFW " << error << ": " << description << '\n';
    });
    if (!glfwInit())
        throw std::runtime_error("GLFW init failed");
    picker.glfw_ready = true;

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    picker.window = glfwCreateWindow(800, 600, "FluidSim - choose a config", nullptr,
                                     nullptr);
    if (picker.window == nullptr)
        throw std::runtime_error("Failed to create an OpenGL 3.3 window");
    glfwMakeContextCurrent(picker.window);
    glfwSwapInterval(1);
    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress)))
        throw std::runtime_error("GLAD failed to load OpenGL");

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui::GetStyle().FontScaleMain = 1.4f;
    ImGui_ImplGlfw_InitForOpenGL(picker.window, true);
    ImGui_ImplOpenGL3_Init("#version 330");
    picker.imgui_ready = true;

    std::filesystem::path current = std::filesystem::current_path();
    std::filesystem::path listed;
    std::vector<DirEntry> entries;
    std::string list_error;
    std::string selected;
    bool selected_is_dir = false;

    std::string chosen;
    while (chosen.empty() && !glfwWindowShouldClose(picker.window) &&
           (should_quit == nullptr || !should_quit())) {
        glfwPollEvents();
        if (current != listed) {
            entries = listDirectory(current, list_error);
            listed = current;
            selected.clear();
            selected_is_dir = false;
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        const ImGuiViewport* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(viewport->WorkPos);
        ImGui::SetNextWindowSize(viewport->WorkSize);
        ImGui::Begin("Choose a config", nullptr,
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoCollapse);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted("Choose a JSON config");
        ImGui::TextWrapped("%s", current.string().c_str());

        const std::filesystem::path parent = current.parent_path();
        if (parent != current && ImGui::Button("Up"))
            current = parent;
        ImGui::Separator();

        if (!list_error.empty())
            ImGui::TextWrapped("%s", list_error.c_str());

        ImGui::BeginChild("entries", ImVec2(0.0f, -ImGui::GetFrameHeightWithSpacing() * 2.0f),
                          ImGuiChildFlags_Borders);
        for (const DirEntry& entry : entries) {
            const bool is_selected = selected == entry.path.string();
            if (!ImGui::Selectable(entry.label.c_str(), is_selected,
                                   ImGuiSelectableFlags_AllowDoubleClick))
                continue;
            selected = entry.path.string();
            selected_is_dir = entry.is_dir;
            if (!ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))
                continue;
            if (entry.is_dir)
                current = entry.path;
            else
                chosen = selected;
        }
        if (entries.empty() && list_error.empty())
            ImGui::TextUnformatted("No JSON files in this folder.");
        ImGui::EndChild();

        const bool can_open = !selected.empty();
        if (!can_open)
            ImGui::BeginDisabled();
        if (ImGui::Button("Open") && can_open) {
            if (selected_is_dir)
                current = std::filesystem::path(selected);
            else
                chosen = selected;
        }
        if (!can_open)
            ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::TextUnformatted(
            "Double-click a folder to open it, or a JSON file to run it.");
        ImGui::PopTextWrapPos();
        ImGui::End();

        ImGui::Render();
        int width = 1;
        int height = 1;
        glfwGetFramebufferSize(picker.window, &width, &height);
        glViewport(0, 0, width, height);
        glClearColor(0.07f, 0.08f, 0.10f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(picker.window);
    }
    return chosen;
}
