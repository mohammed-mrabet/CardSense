// Générateur de cartes d'identité FICTIVES (État « Utopia », code UTO réservé par l'ICAO aux spécimens)
// photographiées dans des conditions variées. Sert aux tests et au benchmark : aucune donnée réelle.
#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "cardsense/mrz.hpp"
#include "cardsense/vision.hpp"

namespace cv::freetype {
class FreeType2;
}

namespace cardsense {

enum class Difficulty { Easy, Medium, Hard };

std::string_view toString(Difficulty difficulty);

struct SynthSample {
    cv::Mat image;                    // photo simulée (BGR)
    cv::Mat card;                     // carte « parfaite » avant mise en scène
    mrz::Identity identity;
    std::vector<std::string> mrzLines;
    Quad corners;                     // coins de la carte dans la photo (ordre géométrique)
    bool upsideDown = false;
    Difficulty difficulty = Difficulty::Easy;
};

class CardSynthesizer {
public:
    // `fontDirectory` contient DejaVuSans.ttf, DejaVuSans-Bold.ttf et DejaVuSansMono.ttf.
    CardSynthesizer(const std::string& fontDirectory, std::uint32_t seed);
    ~CardSynthesizer();

    mrz::Identity randomIdentity();
    cv::Mat renderCard(const mrz::Identity& identity, const std::vector<std::string>& mrzLines);
    SynthSample sample(Difficulty difficulty);

private:
    std::mt19937 rng_;
    cv::Ptr<cv::freetype::FreeType2> regular_, bold_, mono_;

    double uniform(double a, double b);
    int integer(int a, int b);
    bool chance(double p);
    cv::Mat background(cv::Size size, Difficulty difficulty);
};

}  // namespace cardsense
