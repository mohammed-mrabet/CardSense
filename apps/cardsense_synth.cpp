// cardsense_synth : génère un jeu de photos de cartes FICTIVES avec leur vérité terrain (JSON).
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include "cardsense/synth.hpp"
#include "common.hpp"

namespace fs = std::filesystem;
using namespace cardsense;

int main(int argc, char** argv) try {
    cli::Args args(argc, argv);
    const fs::path out = args.option("--out", "dataset");
    const int count = std::stoi(args.option("--count", "30"));
    const auto seed = static_cast<std::uint32_t>(std::stoul(args.option("--seed", "2027")));
    const std::string level = args.option("--difficulty", "mixed");
    const bool saveCards = args.flag("--save-cards");
    CardSynthesizer synth(cli::fontDirectory(args), seed);

    fs::create_directories(out);
    for (int i = 0; i < count; ++i) {
        Difficulty difficulty = level == "easy" ? Difficulty::Easy
                              : level == "medium" ? Difficulty::Medium
                              : level == "hard" ? Difficulty::Hard
                                                : static_cast<Difficulty>(i % 3);
        const auto s = synth.sample(difficulty);
        std::ostringstream name;
        name << std::setw(4) << std::setfill('0') << i;
        cv::imwrite((out / (name.str() + ".jpg")).string(), s.image, {cv::IMWRITE_JPEG_QUALITY, 95});
        if (saveCards) cv::imwrite((out / ("carte_" + name.str() + ".png")).string(), s.card);
        nlohmann::json corners = nlohmann::json::array();
        for (const auto& p : s.corners) corners.push_back({p.x, p.y});
        const nlohmann::json truth{
            {"avertissement", "carte fictive générée automatiquement (État UTO = Utopia, code de spécimen ICAO)"},
            {"difficulte", std::string(toString(difficulty))},
            {"mrz", s.mrzLines},
            {"coins", corners},
            {"carte_retournee", s.upsideDown},
            {"numero_document", s.identity.documentNumber},
            {"date_naissance", s.identity.birthDate.iso()},
            {"date_expiration", s.identity.expiryDate.iso()},
        };
        std::ofstream(out / (name.str() + ".json")) << truth.dump(2) << '\n';
    }
    std::cout << count << " images écrites dans " << out << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Erreur : " << e.what() << '\n';
    return 1;
}
