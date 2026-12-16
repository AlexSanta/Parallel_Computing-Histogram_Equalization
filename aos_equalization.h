#ifndef AOS_EQUALIZATION_H
#define AOS_EQUALIZATION_H

#include <vector>
#include <array>
#include <cstdint>
#include <string>

#include "STBImage.h"
#include "equalization_utils.h"

struct Pixel {
    std::uint8_t r, g, b;
};

std::vector<Pixel> from_STB_to_AoS_seq(const STBImage &stb);
std::vector<Pixel> from_STB_to_AoS_par(const STBImage &stb);

std::array<int, L> compute_histogram_Y_seq(const std::vector<Pixel> &aos);
std::array<int, L> compute_histogram_Y_par(const std::vector<Pixel> &aos);

void apply_equalization_AoS_seq(std::vector<Pixel> &aos, const std::array<std::uint8_t, L> &equalized);
void apply_equalization_AoS_par(std::vector<Pixel> &aos, const std::array<std::uint8_t, L> &equalized);

void update_STB_from_AoS_seq(STBImage &stb, const std::vector<Pixel> &aos);
void update_STB_from_AoS_par(STBImage &stb, const std::vector<Pixel> &aos);

void process_AoS_image_seq(const std::string& inputPath, const std::string& outputPath);
void process_AoS_image_par(const std::string& inputPath, const std::string& outputPath);

#endif