#include "cardsense/synth.hpp"

#include <array>
#include <cctype>
#include <cmath>
#include <stdexcept>

#include <opencv2/freetype.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace cardsense {
namespace {

// Prénoms et noms inventés pour l'exemple : toute ressemblance serait fortuite.
const std::array<const char*, 16> kSurnames{"Benali", "El Amrani", "Lahlou", "Ouazzani", "Tazi", "Bennani",
                                            "Moreau", "Haddou", "Ziani", "Kettani", "Lefèvre", "Chraibi",
                                            "Berrada", "Naciri", "Fassi Fihri", "Rami"};
const std::array<const char*, 16> kGivenNames{"Salma", "Youssef", "Imane", "Karim", "Nadia", "Omar", "Leïla",
                                              "Hamza", "Zoé", "Amine", "Sara", "Mehdi", "Hiba", "Anas",
                                              "Rim", "Ilyas"};

constexpr int kCardWidth = 1000;
constexpr int kCardHeight = 631;

cv::Scalar mix(const cv::Scalar& a, const cv::Scalar& b, double t) { return a * (1 - t) + b * t; }

// `origin` est le coin haut-gauche du texte (bottomLeftOrigin = false).
void drawText(cv::freetype::FreeType2& font, cv::Mat& image, const std::string& text, cv::Point origin,
              int height, cv::Scalar color) {
    font.putText(image, text, origin, height, color, -1, cv::LINE_AA, false);
}

std::string twoDigits(int v) { return (v < 10 ? "0" : "") + std::to_string(v); }

std::string frenchDate(const mrz::Date& d) {
    return twoDigits(d.day) + "." + twoDigits(d.month) + "." + std::to_string(d.year);
}

}  // namespace

std::string_view toString(Difficulty difficulty) {
    switch (difficulty) {
        case Difficulty::Easy: return "facile";
        case Difficulty::Medium: return "moyen";
        case Difficulty::Hard: return "difficile";
    }
    return "?";
}

CardSynthesizer::CardSynthesizer(const std::string& fontDirectory, std::uint32_t seed) : rng_(seed) {
    auto load = [&](const std::string& file) {
        auto font = cv::freetype::createFreeType2();
        const std::string path = fontDirectory + "/" + file;
        try {
            font->loadFontData(path, 0);
        } catch (const cv::Exception&) {
            throw std::runtime_error("police introuvable : " + path);
        }
        return font;
    };
    regular_ = load("DejaVuSans.ttf");
    bold_ = load("DejaVuSans-Bold.ttf");
    mono_ = load("DejaVuSansMono.ttf");
}

CardSynthesizer::~CardSynthesizer() = default;

double CardSynthesizer::uniform(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng_); }
int CardSynthesizer::integer(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng_); }
bool CardSynthesizer::chance(double p) { return uniform(0, 1) < p; }

mrz::Identity CardSynthesizer::randomIdentity() {
    static constexpr std::string_view kAlnum = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    mrz::Identity id;
    id.format = mrz::Format::TD1;
    id.documentCode = "ID";
    id.issuingState = "UTO";
    id.nationality = "UTO";
    id.surname = kSurnames[static_cast<std::size_t>(integer(0, kSurnames.size() - 1))];
    id.givenNames = kGivenNames[static_cast<std::size_t>(integer(0, kGivenNames.size() - 1))];
    if (chance(0.3)) id.givenNames += std::string(" ") + kGivenNames[static_cast<std::size_t>(integer(0, kGivenNames.size() - 1))];
    // Numéro : 2 lettres puis 7 caractères alphanumériques (mélange volontaire de lettres et chiffres).
    id.documentNumber.push_back(static_cast<char>('A' + integer(0, 25)));
    id.documentNumber.push_back(static_cast<char>('A' + integer(0, 25)));
    for (int i = 0; i < 7; ++i) id.documentNumber.push_back(kAlnum[static_cast<std::size_t>(integer(0, kAlnum.size() - 1))]);
    id.birthDate = {integer(1950, 2008), integer(1, 12), integer(1, 28)};
    id.expiryDate = {integer(2027, 2036), integer(1, 12), integer(1, 28)};
    id.sex = chance(0.5) ? 'F' : 'M';
    return id;
}

cv::Mat CardSynthesizer::renderCard(const mrz::Identity& id, const std::vector<std::string>& mrzLines) {
    const cv::Scalar tint(uniform(200, 245), uniform(210, 240), uniform(215, 245));
    const cv::Scalar accent(uniform(90, 150), uniform(60, 110), uniform(20, 60));
    cv::Mat card(kCardHeight, kCardWidth, CV_8UC3);
    // Fond en dégradé.
    for (int y = 0; y < card.rows; ++y)
        card.row(y).setTo(mix(tint, cv::Scalar(248, 246, 240), static_cast<double>(y) / card.rows * 0.6));

    // Guilloches : courbes fines entrelacées, comme sur les vrais documents sécurisés.
    cv::Mat pattern = card.clone();
    const double phase = uniform(0, 6.28);
    for (int k = 0; k < 26; ++k) {
        std::vector<cv::Point> curve;
        for (int x = 0; x <= card.cols; x += 4) {
            const double y = 60 + k * 22 + 18 * std::sin(x * 0.012 + k * 0.45 + phase) + 9 * std::sin(x * 0.031 + k);
            curve.emplace_back(x, static_cast<int>(y));
        }
        cv::polylines(pattern, curve, false, mix(tint, accent, 0.45), 1, cv::LINE_AA);
    }
    cv::addWeighted(pattern, 0.55, card, 0.45, 0, card);

    // Bandeau de titre.
    cv::rectangle(card, {0, 0, card.cols, 74}, accent, -1);
    drawText(*bold_, card, "RÉPUBLIQUE D'UTOPIA", {32, 10}, 26, {255, 255, 255});
    drawText(*regular_, card, "CARTE D'IDENTITÉ — SPÉCIMEN FICTIF / FICTIONAL SPECIMEN", {32, 44}, 18,
             {235, 235, 235});

    // Photo : silhouette générique.
    const cv::Rect photo(34, 98, 190, 236);
    cv::rectangle(card, photo, {205, 205, 200}, -1);
    cv::circle(card, {photo.x + 95, photo.y + 88}, 46, {150, 150, 148}, -1, cv::LINE_AA);
    cv::ellipse(card, {photo.x + 95, photo.y + 236}, {82, 88}, 0, 180, 360, {150, 150, 148}, -1, cv::LINE_AA);
    cv::rectangle(card, photo, mix(accent, {0, 0, 0}, 0.2), 2);

    // Champs imprimés.
    const cv::Scalar label(110, 100, 90), value(30, 30, 30);
    auto field = [&](const std::string& name, const std::string& text, int x, int y) {
        drawText(*regular_, card, name, {x, y}, 16, label);
        drawText(*bold_, card, text, {x, y + 22}, 24, value);
    };
    std::string surnameUpper;
    for (char c : id.surname) surnameUpper.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    field("Nom / Surname", surnameUpper, 252, 112);
    field("Prénoms / Given names", id.givenNames, 252, 170);
    field("Né(e) le / Date of birth", frenchDate(id.birthDate), 252, 228);
    field("Sexe / Sex", std::string(1, id.sex), 560, 228);
    field("Nationalité", id.nationality, 700, 228);
    field("N° du document", id.documentNumber, 252, 286);
    field("Expire le / Expiry", frenchDate(id.expiryDate), 560, 286);

    // Filigrane « SPÉCIMEN » en diagonale.
    cv::Mat watermark = cv::Mat::zeros(card.size(), CV_8UC3);
    drawText(*bold_, watermark, "SPÉCIMEN", {270, 200}, 110, {255, 255, 255});
    const cv::Mat rotation = cv::getRotationMatrix2D({500, 250}, 18, 1.0);
    cv::warpAffine(watermark, watermark, rotation, card.size());
    cv::Mat red(card.size(), CV_8UC3, cv::Scalar(60, 60, 200));
    cv::Mat mask;
    cv::cvtColor(watermark, mask, cv::COLOR_BGR2GRAY);
    cv::Mat blended;
    cv::addWeighted(card, 0.82, red, 0.18, 0, blended);
    blended.copyTo(card, mask);

    // MRZ : zone claire en bas de la carte, police à chasse fixe.
    // Sur une vraie carte TD1, la MRZ est au verso ; ici tout est sur une face pour simplifier la démo.
    const int mrzTop = card.rows - 210;
    cv::Mat zone = card(cv::Rect(0, mrzTop, card.cols, 210));
    cv::addWeighted(zone, 0.35, cv::Mat(zone.size(), CV_8UC3, cv::Scalar(246, 246, 244)), 0.65, 0, zone);
    const int fontHeight = 44;
    const cv::Size textSize = mono_->getTextSize(mrzLines[0], fontHeight, -1, nullptr);
    const int left = (card.cols - textSize.width) / 2;
    for (std::size_t i = 0; i < mrzLines.size(); ++i)
        drawText(*mono_, card, mrzLines[i], {left, mrzTop + 22 + static_cast<int>(i) * 62}, fontHeight, {25, 25, 25});

    cv::rectangle(card, {0, 0, card.cols, card.rows}, mix(accent, {0, 0, 0}, 0.3), 2);
    return card;
}

cv::Mat CardSynthesizer::background(cv::Size size, Difficulty difficulty) {
    // Surface de bureau : couleur unie bruitée, quelques formes pour perturber la détection.
    const cv::Scalar base(uniform(30, 200), uniform(30, 190), uniform(30, 180));
    cv::Mat bg(size, CV_8UC3, base);
    cv::Mat noise(size, CV_8UC3);
    cv::RNG(rng_()).fill(noise, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(difficulty == Difficulty::Easy ? 6 : 14));
    cv::Mat blurredNoise;
    cv::GaussianBlur(noise, blurredNoise, cv::Size(0, 0), 3);
    bg += blurredNoise;
    // Veinage du bois / texture.
    for (int i = 0; i < 40; ++i) {
        const int y = integer(0, size.height);
        cv::line(bg, {0, y}, {size.width, y + integer(-80, 80)}, base * uniform(0.85, 1.15), integer(1, 4), cv::LINE_AA);
    }
    const int distractors = difficulty == Difficulty::Easy ? 0 : integer(1, difficulty == Difficulty::Hard ? 4 : 2);
    for (int i = 0; i < distractors; ++i) {
        const cv::Point a(integer(0, size.width), integer(0, size.height));
        const cv::Scalar color(uniform(0, 255), uniform(0, 255), uniform(0, 255));
        if (chance(0.5)) cv::circle(bg, a, integer(30, 120), color, -1, cv::LINE_AA);
        else cv::rectangle(bg, {a, cv::Point(a.x + integer(60, 260), a.y + integer(20, 90))}, color, -1);
    }
    return bg;
}

SynthSample CardSynthesizer::sample(Difficulty difficulty) {
    SynthSample s;
    s.difficulty = difficulty;
    s.identity = randomIdentity();
    s.mrzLines = mrz::compose(s.identity);
    s.card = renderCard(s.identity, s.mrzLines);

    const int level = static_cast<int>(difficulty);
    const cv::Size canvasSize(1600, 1200);
    cv::Mat scene = background(canvasSize, difficulty);

    // Placement : taille, rotation, perspective, éventuellement carte retournée.
    const std::array<double, 3> maxAngle{8, 25, 40}, maxSkew{0.02, 0.05, 0.09};
    const std::array<std::pair<double, double>, 3> widthRange{{{0.62, 0.8}, {0.5, 0.72}, {0.42, 0.65}}};
    const double width = canvasSize.width * uniform(widthRange[level].first, widthRange[level].second);
    const double height = width / kId1AspectRatio;
    const double angle = uniform(-maxAngle[level], maxAngle[level]) * CV_PI / 180.0;
    s.upsideDown = level > 0 && chance(0.2);

    std::array<cv::Point2f, 4> placed;
    for (int attempt = 0; attempt < 50; ++attempt) {
        const cv::Point2f center(static_cast<float>(uniform(width * 0.6, canvasSize.width - width * 0.6)),
                                 static_cast<float>(uniform(height * 0.7, canvasSize.height - height * 0.7)));
        const std::array<cv::Point2f, 4> local{cv::Point2f{float(-width / 2), float(-height / 2)},
                                               cv::Point2f{float(width / 2), float(-height / 2)},
                                               cv::Point2f{float(width / 2), float(height / 2)},
                                               cv::Point2f{float(-width / 2), float(height / 2)}};
        bool inside = true;
        for (int i = 0; i < 4; ++i) {
            const double skew = maxSkew[level] * width;
            const double x = local[i].x + uniform(-skew, skew), y = local[i].y + uniform(-skew, skew);
            placed[i] = center + cv::Point2f(static_cast<float>(x * std::cos(angle) - y * std::sin(angle)),
                                             static_cast<float>(x * std::sin(angle) + y * std::cos(angle)));
            inside &= placed[i].x > 20 && placed[i].y > 20 && placed[i].x < static_cast<float>(canvasSize.width - 20) &&
                      placed[i].y < static_cast<float>(canvasSize.height - 20);
        }
        if (inside) break;
    }
    // Carte retournée : le coin haut-gauche de la carte se retrouve en bas à droite.
    std::array<cv::Point2f, 4> target = placed;
    if (s.upsideDown) target = {placed[2], placed[3], placed[0], placed[1]};

    const std::array<cv::Point2f, 4> source{cv::Point2f{0, 0}, cv::Point2f{float(kCardWidth - 1), 0},
                                            cv::Point2f{float(kCardWidth - 1), float(kCardHeight - 1)},
                                            cv::Point2f{0, float(kCardHeight - 1)}};
    const cv::Mat transform = cv::getPerspectiveTransform(source.data(), target.data());
    cv::Mat warped, mask;
    cv::warpPerspective(s.card, warped, transform, canvasSize, cv::INTER_LINEAR);
    cv::warpPerspective(cv::Mat(s.card.size(), CV_8U, cv::Scalar(255)), mask, transform, canvasSize, cv::INTER_LINEAR);

    // Ombre portée douce.
    cv::Mat shadow;
    cv::GaussianBlur(mask, shadow, cv::Size(0, 0), 14);
    cv::Mat shifted;
    const cv::Mat offset = (cv::Mat_<double>(2, 3) << 1, 0, 10, 0, 1, 14);
    cv::warpAffine(shadow, shifted, offset, canvasSize);
    std::vector<cv::Mat> channels;
    cv::split(scene, channels);
    for (auto& c : channels) {
        cv::Mat f;
        c.convertTo(f, CV_32F);
        cv::Mat s32;
        shifted.convertTo(s32, CV_32F, 0.45 / 255.0);
        f = f.mul(1.0 - s32);
        f.convertTo(c, CV_8U);
    }
    cv::merge(channels, scene);
    warped.copyTo(scene, mask > 128);

    // Éclairage non uniforme.
    cv::Mat light(canvasSize, CV_32F);
    const double gx = uniform(-0.25, 0.25) * level, gy = uniform(-0.2, 0.2) * level;
    for (int y = 0; y < light.rows; ++y)
        for (int x = 0; x < light.cols; ++x)
            light.at<float>(y, x) = static_cast<float>(1.0 + gx * (x / double(light.cols) - 0.5) + gy * (y / double(light.rows) - 0.5));
    cv::Mat sceneF;
    scene.convertTo(sceneF, CV_32FC3);
    cv::Mat light3;
    cv::merge(std::vector<cv::Mat>{light, light, light}, light3);
    sceneF = sceneF.mul(light3);

    // Reflet (lampe, flash) sur une partie de la carte.
    if (level == 2 && chance(0.4)) {
        cv::Mat glare = cv::Mat::zeros(canvasSize, CV_32F);
        const cv::Point2f c = placed[integer(0, 3)] * 0.6f + (placed[0] + placed[2]) * 0.2f;
        cv::ellipse(glare, c, cv::Size(integer(60, 140), integer(30, 80)), uniform(0, 180), 0, 360, cv::Scalar(1), -1);
        cv::GaussianBlur(glare, glare, cv::Size(0, 0), 25);
        cv::Mat glare3;
        cv::merge(std::vector<cv::Mat>{glare, glare, glare}, glare3);
        sceneF += glare3 * 260.0;
    }
    sceneF.convertTo(scene, CV_8UC3);

    // Flou de mise au point, bruit du capteur, compression JPEG.
    const std::array<std::pair<double, double>, 3> blur{{{0.0, 0.6}, {0.4, 1.2}, {0.8, 1.9}}};
    const double sigma = uniform(blur[level].first, blur[level].second);
    if (sigma > 0.2) cv::GaussianBlur(scene, scene, cv::Size(0, 0), sigma);
    cv::Mat noise(canvasSize, CV_16SC3);
    cv::RNG(rng_()).fill(noise, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(2.0 + 3.0 * level));
    cv::Mat scene16;
    scene.convertTo(scene16, CV_16SC3);
    scene16 += noise;
    scene16.convertTo(scene, CV_8UC3);
    const std::array<int, 3> quality{92, 78, 60};
    std::vector<uchar> jpeg;
    cv::imencode(".jpg", scene, jpeg, {cv::IMWRITE_JPEG_QUALITY, quality[level]});
    s.image = cv::imdecode(jpeg, cv::IMREAD_COLOR);

    s.corners = toLandscape(orderCorners({placed.begin(), placed.end()}));
    return s;
}

}  // namespace cardsense
