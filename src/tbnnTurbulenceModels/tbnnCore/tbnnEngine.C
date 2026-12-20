/*---------------------------------------------------------------------------*\
  cfd-openfoam-tbnn: Tensor Basis Neural Network inference engine (C++17)
\*---------------------------------------------------------------------------*/

#include "tbnnEngine.H"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

#ifdef USE_RUST_KERNELS
#include "cfd_kernels.h"
#endif

#ifdef USE_LIBTORCH
#include <torch/script.h>
#endif

namespace Foam
{
namespace tbnn
{

namespace
{

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kEps = 1e-12;

// =========================================================================
// 3x3 Matrix Algebra in float64
// =========================================================================

inline Mat3 zeroMat() noexcept
{
    return {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
}

inline Mat3 eyeMat() noexcept
{
    return {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
}

inline Mat3 transpose(const Mat3& a) noexcept
{
    return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]};
}

inline Mat3 add(const Mat3& a, const Mat3& b) noexcept
{
    Mat3 c;
    for (int i = 0; i < 9; ++i) c[i] = a[i] + b[i];
    return c;
}

inline Mat3 sub(const Mat3& a, const Mat3& b) noexcept
{
    Mat3 c;
    for (int i = 0; i < 9; ++i) c[i] = a[i] - b[i];
    return c;
}

inline Mat3 scale(const Mat3& a, double s) noexcept
{
    Mat3 c;
    for (int i = 0; i < 9; ++i) c[i] = a[i] * s;
    return c;
}

inline Mat3 matmul(const Mat3& a, const Mat3& b) noexcept
{
    Mat3 c = zeroMat();
    for (int i = 0; i < 3; ++i)
    {
        for (int k = 0; k < 3; ++k)
        {
            const double aik = a[3 * i + k];
            c[3 * i + 0] += aik * b[3 * k + 0];
            c[3 * i + 1] += aik * b[3 * k + 1];
            c[3 * i + 2] += aik * b[3 * k + 2];
        }
    }
    return c;
}

inline double trace(const Mat3& a) noexcept
{
    return a[0] + a[4] + a[8];
}

inline double frobNorm(const Mat3& a) noexcept
{
    double s = 0.0;
    for (double v : a) s += v * v;
    return std::sqrt(s);
}

inline Mat3 symmPart(const Mat3& a) noexcept
{
    return scale(add(a, transpose(a)), 0.5);
}

inline Mat3 deviatoric(const Mat3& a) noexcept
{
    const double t = trace(a) / 3.0;
    Mat3 out = a;
    out[0] -= t;
    out[4] -= t;
    out[8] -= t;
    return out;
}

inline Mat3 antisymmFromVec(const Vec3& v) noexcept
{
    // A_ij = -eps_ijk v_k -> [[0, -vz, vy], [vz, 0, -vx], [-vy, vx, 0]]
    return {
         0.0,  -v[2],  v[1],
         v[2],  0.0,  -v[0],
        -v[1],  v[0],  0.0
    };
}

// =========================================================================
// Pope (1975) 5 Invariants & 10 Basis Tensors + Wu (2018) 47 Invariants
// =========================================================================

std::array<double, 5> popeInvariants(const Mat3& s, const Mat3& r) noexcept
{
    const Mat3 s2 = matmul(s, s);
    const Mat3 r2 = matmul(r, r);
    const Mat3 s3 = matmul(s2, s);
    return {
        trace(s2),
        trace(r2),
        trace(s3),
        trace(matmul(r2, s)),
        trace(matmul(r2, s2))
    };
}

std::array<Mat3, 10> popeBasis(const Mat3& s, const Mat3& r) noexcept
{
    const Mat3 s2 = matmul(s, s);
    const Mat3 r2 = matmul(r, r);
    const Mat3 sr = matmul(s, r);
    const Mat3 rs = matmul(r, s);
    const Mat3 s2r = matmul(s2, r);
    const Mat3 rs2 = matmul(r, s2);
    const Mat3 r2s = matmul(r2, s);
    const Mat3 sr2 = matmul(s, r2);
    const Mat3 r2s2 = matmul(r2, s2);
    const Mat3 s2r2 = matmul(s2, r2);

    std::array<Mat3, 10> t;
    t[0] = deviatoric(symmPart(s));
    t[1] = deviatoric(symmPart(sub(sr, rs)));
    t[2] = deviatoric(symmPart(s2));
    t[3] = deviatoric(symmPart(r2));
    t[4] = deviatoric(symmPart(sub(matmul(r, s2), matmul(s2, r))));
    t[5] = deviatoric(symmPart(add(r2s, sr2)));
    t[6] = deviatoric(symmPart(sub(matmul(r, sr2), matmul(r2s, r))));
    t[7] = deviatoric(symmPart(sub(matmul(s, rs2), matmul(s2r, s))));
    t[8] = deviatoric(symmPart(add(r2s2, s2r2)));
    t[9] = deviatoric(symmPart(sub(matmul(r, s2r2), matmul(r2s2, r))));
    return t;
}

std::array<double, 47> wu47Invariants
(
    const Mat3& s,
    const Mat3& r,
    const Mat3& ap,
    const Mat3& ak
) noexcept
{
    // Exact ordering matching cfd-torch-labs/src/physics/turbulence/wu2018_invariants.py
    const Mat3 s2 = matmul(s, s);
    const Mat3 s3 = matmul(s2, s);
    const Mat3 r2 = matmul(r, r);
    const Mat3 ap2 = matmul(ap, ap);
    const Mat3 ak2 = matmul(ak, ak);

    const Mat3 rap = matmul(r, ap);
    const Mat3 rak = matmul(r, ak);
    const Mat3 apak = matmul(ap, ak);
    const Mat3 r2s = matmul(r2, s);
    const Mat3 ap2s = matmul(ap2, s);
    const Mat3 ak2s = matmul(ak2, s);

    auto tr2 = [](const Mat3& a, const Mat3& b) { return trace(matmul(a, b)); };
    auto tr3 = [](const Mat3& a, const Mat3& b, const Mat3& c)
    {
        return trace(matmul(matmul(a, b), c));
    };
    auto tr4 = [](const Mat3& a, const Mat3& b, const Mat3& c, const Mat3& d)
    {
        return trace(matmul(matmul(matmul(a, b), c), d));
    };

    std::array<double, 47> inv{};
    int idx = 0;

    // Pure S (2)
    inv[idx++] = trace(s2);
    inv[idx++] = trace(s3);
    // Pure antisymmetric {R, A_p, A_k} (7)
    inv[idx++] = trace(r2);
    inv[idx++] = trace(ap2);
    inv[idx++] = trace(ak2);
    inv[idx++] = trace(rap);
    inv[idx++] = trace(rak);
    inv[idx++] = trace(apak);
    inv[idx++] = tr2(rap, ak);
    // S + 1 antisymmetric (9)
    inv[idx++] = trace(r2s);
    inv[idx++] = trace(ap2s);
    inv[idx++] = trace(ak2s);
    inv[idx++] = tr2(r2, s2);
    inv[idx++] = tr2(ap2, s2);
    inv[idx++] = tr2(ak2, s2);
    inv[idx++] = tr3(r2s, r, s2);
    inv[idx++] = tr3(ap2s, ap, s2);
    inv[idx++] = tr3(ak2s, ak, s2);
    // S + 2 antisymmetric (24)
    inv[idx++] = tr2(rap, s);
    inv[idx++] = tr2(rak, s);
    inv[idx++] = tr2(apak, s);
    inv[idx++] = tr2(rap, s2);
    inv[idx++] = tr2(rak, s2);
    inv[idx++] = tr2(apak, s2);
    inv[idx++] = tr3(r2, ap, s);
    inv[idx++] = tr3(ap2, r, s);
    inv[idx++] = tr3(r2, ak, s);
    inv[idx++] = tr3(ak2, r, s);
    inv[idx++] = tr3(ap2, ak, s);
    inv[idx++] = tr3(ak2, ap, s);
    inv[idx++] = tr3(r2, ap, s2);
    inv[idx++] = tr3(ap2, r, s2);
    inv[idx++] = tr3(r2, ak, s2);
    inv[idx++] = tr3(ak2, r, s2);
    inv[idx++] = tr3(ap2, ak, s2);
    inv[idx++] = tr3(ak2, ap, s2);
    inv[idx++] = tr3(r2s, ap, s2);
    inv[idx++] = tr3(ap2s, r, s2);
    inv[idx++] = tr3(r2s, ak, s2);
    inv[idx++] = tr3(ak2s, r, s2);
    inv[idx++] = tr3(ap2s, ak, s2);
    inv[idx++] = tr3(ak2s, ap, s2);
    // S + 3 antisymmetric (5)
    inv[idx++] = tr3(rap, ak, s);
    inv[idx++] = tr3(rak, ap, s);
    inv[idx++] = tr3(rap, ak, s2);
    inv[idx++] = tr3(rak, ap, s2);
    inv[idx++] = tr4(rap, s, ak, s2);

    return inv;
}

// =========================================================================
// Minimal Recursive-Descent JSON Parser (Zero External Dependencies)
// =========================================================================

struct JsonVal
{
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& key) const
    {
        if (type != Object) return nullptr;
        auto it = obj.find(key);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

class JsonParser
{
    const std::string& s_;
    std::size_t pos_ = 0;

    void skipWs()
    {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_])))
        {
            ++pos_;
        }
    }

    char peek() const
    {
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected EOF in JSON");
        return s_[pos_];
    }

    std::string parseString()
    {
        if (peek() != '"') throw std::runtime_error("Expected '\"' in JSON");
        ++pos_;
        std::string out;
        while (pos_ < s_.size())
        {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\')
            {
                if (pos_ >= s_.size()) throw std::runtime_error("Truncated escape in JSON");
                char e = s_[pos_++];
                switch (e)
                {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            }
            else
            {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string in JSON");
    }

    double parseNumber()
    {
        const std::size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.')
        {
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E'))
        {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        return std::stod(s_.substr(start, pos_ - start));
    }

public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    JsonVal parse()
    {
        skipWs();
        char c = peek();
        JsonVal v;
        if (c == '{')
        {
            v.type = JsonVal::Object;
            ++pos_;
            skipWs();
            if (peek() == '}') { ++pos_; return v; }
            while (true)
            {
                skipWs();
                std::string k = parseString();
                skipWs();
                if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
                ++pos_;
                v.obj[std::move(k)] = parse();
                skipWs();
                if (peek() == '}') { ++pos_; break; }
                if (peek() != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
                ++pos_;
            }
        }
        else if (c == '[')
        {
            v.type = JsonVal::Array;
            ++pos_;
            skipWs();
            if (peek() == ']') { ++pos_; return v; }
            while (true)
            {
                v.arr.push_back(parse());
                skipWs();
                if (peek() == ']') { ++pos_; break; }
                if (peek() != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
                ++pos_;
            }
        }
        else if (c == '"')
        {
            v.type = JsonVal::String;
            v.str = parseString();
        }
        else if (c == 't' && s_.compare(pos_, 4, "true") == 0)
        {
            v.type = JsonVal::Bool;
            v.b = true;
            pos_ += 4;
        }
        else if (c == 'f' && s_.compare(pos_, 5, "false") == 0)
        {
            v.type = JsonVal::Bool;
            v.b = false;
            pos_ += 5;
        }
        else if (c == 'n' && s_.compare(pos_, 4, "null") == 0)
        {
            v.type = JsonVal::Null;
            pos_ += 4;
        }
        else
        {
            v.type = JsonVal::Number;
            v.num = parseNumber();
        }
        return v;
    }
};

struct ScratchBuf
{
    std::vector<double> a;
    std::vector<double> b;
    std::vector<double> c;
    std::vector<double> out;
};

struct LinearLayer
{
    std::size_t outDim = 0;
    std::size_t inDim = 0;
    std::vector<double> weight; // row-major [outDim * inDim]
    std::vector<double> bias;   // [outDim]

    void forwardInto(const std::vector<double>& x, std::vector<double>& y) const
    {
        y.resize(outDim);
        const double* __restrict xPtr = x.data();
        double* __restrict yPtr = y.data();
        const double* __restrict wPtr = weight.data();
        const bool hasBias = !bias.empty();
        for (std::size_t i = 0; i < outDim; ++i)
        {
            double acc = hasBias ? bias[i] : 0.0;
            const double* __restrict row = wPtr + i * inDim;
            for (std::size_t j = 0; j < inDim; ++j) acc += row[j] * xPtr[j];
            yPtr[i] = acc;
        }
    }
};

struct LayerNorm1D
{
    std::vector<double> weight;
    std::vector<double> bias;

    void forwardInto(const std::vector<double>& x, std::vector<double>& y) const
    {
        const std::size_t n = x.size();
        y.resize(n);
        double mean = 0.0;
        for (std::size_t i = 0; i < n; ++i) mean += x[i];
        mean /= static_cast<double>(n);
        double var = 0.0;
        for (std::size_t i = 0; i < n; ++i) { const double d = x[i] - mean; var += d * d; }
        var /= static_cast<double>(n);
        const double invStd = 1.0 / std::sqrt(var + 1e-5);
        for (std::size_t i = 0; i < n; ++i)
        {
            y[i] = (x[i] - mean) * invStd * weight[i] + bias[i];
        }
    }
};

enum class Activation { SiLU, LeakyReLU, Tanh, ReLU, GELU };

inline double applyActivation(double v, Activation act) noexcept
{
    switch (act)
    {
        case Activation::SiLU:
            return v / (1.0 + std::exp(-v));
        case Activation::LeakyReLU:
            return (v >= 0.0) ? v : 0.01 * v;
        case Activation::Tanh:
            return std::tanh(v);
        case Activation::ReLU:
            return (v > 0.0) ? v : 0.0;
        case Activation::GELU:
            return 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
    }
    return v;
}

inline Activation parseActivation(const std::string& name, Activation fallback) noexcept
{
    if (name == "silu" || name == "swish") return Activation::SiLU;
    if (name == "leaky_relu" || name == "leakyrelu") return Activation::LeakyReLU;
    if (name == "tanh") return Activation::Tanh;
    if (name == "relu") return Activation::ReLU;
    if (name == "gelu") return Activation::GELU;
    return fallback;
}

struct ResBlock
{
    LayerNorm1D norm;
    LinearLayer fc1;
    LinearLayer fc2;
    Activation act = Activation::SiLU;

    void forwardInPlace(std::vector<double>& x, ScratchBuf& buf) const
    {
        norm.forwardInto(x, buf.b);
        fc1.forwardInto(buf.b, buf.c);
        for (double& v : buf.c) v = applyActivation(v, act);
        fc2.forwardInto(buf.c, buf.b);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += buf.b[i];
    }
};

std::vector<double> extractVec1D(const JsonVal& v)
{
    std::vector<double> out;
    out.reserve(v.arr.size());
    for (const auto& elem : v.arr) out.push_back(elem.num);
    return out;
}

LinearLayer extractLinear(const JsonVal& sd, const std::string& prefix)
{
    const JsonVal* w = sd.get(prefix + ".weight");
    const JsonVal* b = sd.get(prefix + ".bias");
    if (!w || w->type != JsonVal::Array)
    {
        throw std::runtime_error("Missing weight matrix: " + prefix + ".weight");
    }
    LinearLayer layer;
    layer.outDim = w->arr.size();
    layer.inDim = layer.outDim > 0 ? w->arr[0].arr.size() : 0;
    layer.weight.reserve(layer.outDim * layer.inDim);
    for (const auto& row : w->arr)
    {
        for (const auto& val : row.arr) layer.weight.push_back(val.num);
    }
    if (b && b->type == JsonVal::Array) layer.bias = extractVec1D(*b);
    return layer;
}

LayerNorm1D extractLayerNorm(const JsonVal& sd, const std::string& prefix)
{
    const JsonVal* w = sd.get(prefix + ".weight");
    const JsonVal* b = sd.get(prefix + ".bias");
    if (!w || !b) throw std::runtime_error("Missing LayerNorm weights: " + prefix);
    return {extractVec1D(*w), extractVec1D(*b)};
}

struct SingleMemberNet
{
    enum Kind { Boussinesq, LingMlp, ResidualResNet } kind = Boussinesq;
    Activation act = Activation::SiLU;
    double cMu = 0.09;
    double minLogVar = -13.0;
    double maxLogVar = 0.0;
    bool hasLogVarHead = false;
    std::array<double, 10> anchor{};
    std::vector<LinearLayer> mlpLayers;
    LinearLayer inputProj;
    std::vector<ResBlock> blocks;
    LayerNorm1D finalNorm;
    LinearLayer head;
    LinearLayer logVarHead;

    std::pair<std::array<double, 10>, double> predictCoeffsAndLogVar(
        const std::vector<double>& feats,
        ScratchBuf& buf
    ) const
    {
        std::array<double, 10> g{};
        double logVar = 0.0;
        if (kind == Boussinesq)
        {
            g[0] = -cMu;
            return {g, 0.0};
        }
        if (kind == LingMlp)
        {
            buf.a.assign(feats.begin(), feats.end());
            for (const auto& layer : mlpLayers)
            {
                layer.forwardInto(buf.a, buf.b);
                for (double& v : buf.b) v = applyActivation(v, act);
                buf.a.swap(buf.b);
            }
            head.forwardInto(buf.a, buf.out);
            for (std::size_t i = 0; i < std::min<std::size_t>(10, buf.out.size()); ++i)
            {
                g[i] = buf.out[i];
            }
            return {g, 0.0};
        }
        // ResidualResNet (residual_tbnn / heteroscedastic_tbnn)
        inputProj.forwardInto(feats, buf.a);
        for (const auto& blk : blocks) blk.forwardInPlace(buf.a, buf);
        finalNorm.forwardInto(buf.a, buf.b);
        head.forwardInto(buf.b, buf.out);
        for (std::size_t i = 0; i < 10; ++i)
        {
            g[i] = anchor[i] + (i < buf.out.size() ? buf.out[i] : 0.0);
        }
        if (hasLogVarHead)
        {
            logVarHead.forwardInto(buf.b, buf.out);
            if (!buf.out.empty())
            {
                // Smooth bounded clamping matching PyTorch HeteroscedasticTBNN:
                //   log_var = min_log_var + (max_log_var - min_log_var) * sigmoid(raw_lv)
                const double sig = 1.0 / (1.0 + std::exp(-buf.out[0]));
                logVar = minLogVar + (maxLogVar - minLogVar) * sig;
            }
        }
        return {g, logVar};
    }
};

SingleMemberNet loadMember(
    const JsonVal& sd,
    const std::string& modelName,
    const std::string& pfx,
    double cMu,
    const std::string& activationName,
    double minLogVar,
    double maxLogVar
)
{
    SingleMemberNet net;
    net.cMu = cMu;
    net.minLogVar = minLogVar;
    net.maxLogVar = maxLogVar;
    if (modelName == "boussinesq")
    {
        net.kind = SingleMemberNet::Boussinesq;
        return net;
    }

    if (modelName == "ling_tbnn")
    {
        net.kind = SingleMemberNet::LingMlp;
        // Faithful Ling et al. (2016) default is LeakyReLU(0.01) when activation is omitted
        net.act = parseActivation(activationName, Activation::LeakyReLU);
        for (int idx = 0; idx < 32; idx += 2)
        {
            const std::string key = pfx + "backbone." + std::to_string(idx);
            if (!sd.get(key + ".weight")) break;
            net.mlpLayers.push_back(extractLinear(sd, key));
        }
        net.head = extractLinear(sd, pfx + "head");
        return net;
    }

    // residual_tbnn or heteroscedastic_tbnn
    net.kind = SingleMemberNet::ResidualResNet;
    net.act = parseActivation(activationName, Activation::SiLU);
    if (const JsonVal* anc = sd.get(pfx + "boussinesq_anchor"))
    {
        const auto v = extractVec1D(*anc);
        for (std::size_t i = 0; i < std::min<std::size_t>(10, v.size()); ++i) net.anchor[i] = v[i];
    }
    else
    {
        net.anchor[0] = -cMu;
    }
    net.inputProj = extractLinear(sd, pfx + "input_proj");
    for (int i = 0; i < 32; ++i)
    {
        const std::string blkKey = pfx + "blocks." + std::to_string(i);
        if (!sd.get(blkKey + ".fc1.weight")) break;
        ResBlock blk;
        blk.norm = extractLayerNorm(sd, blkKey + ".norm");
        blk.fc1 = extractLinear(sd, blkKey + ".fc1");
        blk.fc2 = extractLinear(sd, blkKey + ".fc2");
        blk.act = net.act;
        net.blocks.push_back(std::move(blk));
    }
    net.finalNorm = extractLayerNorm(sd, pfx + "final_norm");
    if (sd.get(pfx + "coeff_head.weight"))
    {
        net.head = extractLinear(sd, pfx + "coeff_head");
    }
    else
    {
        net.head = extractLinear(sd, pfx + "head");
    }
    if (sd.get(pfx + "log_var_head.weight"))
    {
        net.logVarHead = extractLinear(sd, pfx + "log_var_head");
        net.hasLogVarHead = true;
    }
    return net;
}

} // End anonymous namespace

// =========================================================================
// TbnnEngine::Impl
// =========================================================================

struct SpartaModel
{
    int maxPolyInvariants = 5;
    std::vector<int> basisIndices;
    std::vector<std::vector<int>> exponents; // [nPoly][maxPolyInvariants]
    std::array<double, 10> anchor{};
    std::vector<std::vector<double>> anisotropyCoeffs; // [nActiveBasis][nPoly]
    std::vector<double> rkCoeffs;                      // [nPoly]
    double rkClipMin = -0.045;
    double rkClipMax = 0.0315;
    bool hasRk = false;

    std::pair<std::array<double, 10>, double> evaluate(const std::vector<double>& feats) const noexcept
    {
        std::array<double, 10> g = anchor;
        const std::size_t nPoly = exponents.size();
        const std::size_t nFeat = std::min<std::size_t>(
            static_cast<std::size_t>(maxPolyInvariants), feats.size()
        );
        double rkRaw = 0.0;
        for (std::size_t p = 0; p < nPoly; ++p)
        {
            double mon = 1.0;
            const auto& expRow = exponents[p];
            for (std::size_t j = 0; j < std::min(nFeat, expRow.size()); ++j)
            {
                const int pw = expRow[j];
                if (pw == 1)
                {
                    mon *= feats[j];
                }
                else if (pw == 2)
                {
                    mon *= feats[j] * feats[j];
                }
                else if (pw > 2)
                {
                    for (int k = 0; k < pw; ++k) mon *= feats[j];
                }
            }
            for (std::size_t b = 0; b < basisIndices.size(); ++b)
            {
                const int bi = basisIndices[b];
                if (bi >= 0 && bi < 10 && p < anisotropyCoeffs[b].size())
                {
                    g[static_cast<std::size_t>(bi)] += anisotropyCoeffs[b][p] * mon;
                }
            }
            if (hasRk && p < rkCoeffs.size())
            {
                rkRaw += rkCoeffs[p] * mon;
            }
        }
        const double rkClamped = hasRk ? std::clamp(rkRaw, rkClipMin, rkClipMax) : 0.0;
        return {g, rkClamped};
    }
};

struct TbnnEngine::Impl
{
    bool isLoaded = false;
    bool isSparta = false;
    std::string modelName = "boussinesq";
    std::string invariantSet = "pope5";
    std::string scaling = "ling2016";
    std::string invariantNorm = "rational";
    std::string activation = "";
    bool hasMaxNorm = false;
    double maxNorm = 0.0;
    bool standardize = true;
    bool expectOpenfoamGrad = true;
    double cMu = 0.09;
    double minLogVar = -13.0;
    double maxLogVar = 0.0;
    std::vector<double> featMean;
    std::vector<double> featStd;
    std::vector<SingleMemberNet> members;
    SpartaModel sparta;

#ifdef USE_RUST_KERNELS
    CfdTbnnHandle* rustHandle = nullptr;
    ~Impl()
    {
        if (rustHandle) cfd_tbnn_free(rustHandle);
    }
#endif

#ifdef USE_LIBTORCH
    torch::jit::script::Module torchModule;
    bool useTorch = false;
#endif
};

TbnnEngine::TbnnEngine() : impl_(std::make_unique<Impl>()) {}
TbnnEngine::~TbnnEngine() = default;
TbnnEngine::TbnnEngine(TbnnEngine&&) noexcept = default;
TbnnEngine& TbnnEngine::operator=(TbnnEngine&&) noexcept = default;

bool TbnnEngine::loaded() const noexcept { return impl_->isLoaded; }
const std::string& TbnnEngine::modelName() const noexcept { return impl_->modelName; }
const std::string& TbnnEngine::invariantSet() const noexcept { return impl_->invariantSet; }
const std::string& TbnnEngine::scaling() const noexcept { return impl_->scaling; }
bool TbnnEngine::needsPressureAndKGradients() const noexcept
{
    return impl_->invariantSet == "wu47";
}
bool TbnnEngine::hasRkCorrection() const noexcept
{
    return impl_->isSparta && impl_->sparta.hasRk;
}
double TbnnEngine::cMu() const noexcept { return impl_->cMu; }

double TbnnEngine::computeEffectiveNuT
(
    double g1,
    const Mat3& gradU,
    double k,
    double epsilon,
    double cMuMin,
    double cMuMax
) const noexcept
{
    const double ki = std::max(k, kEps);
    const double ei = std::max(epsilon, kEps);
    const double baseNuT = ki*ki/ei;
    const double posNegG1 = std::max(-g1, 0.0);

    // Traceless symmetric strain-rate tensor S (invariant under transpose)
    const Mat3 s = deviatoric(symmPart(gradU));
    const double sNorm = frobNorm(s);

    double rawNuT = 0.0;
    if (impl_->scaling == "wu2018")
    {
        // b_lin = g1 * S / (||S||_F + eps/k) = -(nu_t^eff / k) * S
        rawNuT = posNegG1*ki/std::max(sNorm + ei/ki, kEps);
    }
    else
    {
        // ling2016: b_lin = g1 * cap * (k/eps) * S = -(nu_t^eff / k) * S
        double cap = 1.0;
        if (impl_->hasMaxNorm && impl_->maxNorm > 0.0)
        {
            const double sHatNorm = std::max((ki/ei)*sNorm, kEps);
            cap = std::min(1.0, impl_->maxNorm/sHatNorm);
        }
        rawNuT = posNegG1*cap*baseNuT;
    }

    return std::clamp(rawNuT, cMuMin*baseNuT, cMuMax*baseNuT);
}

std::string TbnnEngine::backendName() const
{
#ifdef USE_RUST_KERNELS
    return "rust-c-abi";
#elif defined(USE_LIBTORCH)
    if (impl_->useTorch) return "libtorch";
    return "cpp-json-abi-v1";
#else
    return "cpp-json-abi-v1";
#endif
}

Vec3 TbnnEngine::symmetricEigenvalues3x3(const Mat3& aIn) noexcept
{
    const double a00 = aIn[0];
    const double a01 = 0.5 * (aIn[1] + aIn[3]);
    const double a02 = 0.5 * (aIn[2] + aIn[6]);
    const double a11 = aIn[4];
    const double a12 = 0.5 * (aIn[5] + aIn[7]);
    const double a22 = aIn[8];

    const double p1 = a01 * a01 + a02 * a02 + a12 * a12;
    if (p1 < 1e-28)
    {
        Vec3 e = {a00, a11, a22};
        if (e[1] > e[0]) std::swap(e[0], e[1]);
        if (e[2] > e[1]) std::swap(e[1], e[2]);
        if (e[1] > e[0]) std::swap(e[0], e[1]);
        return e;
    }

    const double q = (a00 + a11 + a22) / 3.0;
    const double d0 = a00 - q;
    const double d1 = a11 - q;
    const double d2 = a22 - q;
    const double p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1;
    const double p = std::sqrt(p2 / 6.0);

    const double invP = 1.0 / p;
    const double b00 = d0 * invP, b11 = d1 * invP, b22 = d2 * invP;
    const double b01 = a01 * invP, b02 = a02 * invP, b12 = a12 * invP;

    const double detB =
        b00 * (b11 * b22 - b12 * b12)
      - b01 * (b01 * b22 - b12 * b02)
      + b02 * (b01 * b12 - b11 * b02);
    const double r = std::max(-1.0, std::min(1.0, 0.5 * detB));
    const double phi = std::acos(r) / 3.0;

    const double eig1 = q + 2.0 * p * std::cos(phi);
    const double eig3 = q + 2.0 * p * std::cos(phi + (2.0 * kPi / 3.0));
    const double eig2 = 3.0 * q - eig1 - eig3;
    return {eig1, eig2, eig3};
}

Mat3 TbnnEngine::projectRealizable(const Mat3& bIn, bool* wasProjected) noexcept
{
    // Exact isotropic radial contraction matching cfd-torch-labs/src/physics/turbulence/realizability.py
    // Preserves eigenvectors, symmetry, and zero trace whenever lambda_min < -1/3 or lambda_max > 2/3.
    const Mat3 bDev = deviatoric(symmPart(bIn));
    const Vec3 evals = symmetricEigenvalues3x3(bDev);
    const double lamMax = evals[0];
    const double lamMin = evals[2];

    const double eps = 1e-9;
    const double alphaLow = (lamMin < (-1.0 / 3.0)) ? ((1.0 / 3.0) / std::max(-lamMin, eps)) : 1.0;
    const double alphaHigh = (lamMax > (2.0 / 3.0)) ? ((2.0 / 3.0) / std::max(lamMax, eps)) : 1.0;
    const double alpha = std::clamp(std::min(alphaLow, alphaHigh), 0.0, 1.0);

    const bool projected = (alpha < 1.0);
    if (wasProjected) *wasProjected = projected;
    return projected ? scale(bDev, alpha) : bDev;
}

void TbnnEngine::load(const std::string& modelPath)
{
#ifdef USE_LIBTORCH
    if (modelPath.size() >= 3 && modelPath.substr(modelPath.size() - 3) == ".pt")
    {
        impl_->torchModule = torch::jit::load(modelPath);
        impl_->torchModule.eval();
        impl_->useTorch = true;
        impl_->isLoaded = true;
        impl_->modelName = "libtorch_script";
        return;
    }
#endif

    std::ifstream ifs(modelPath);
    if (!ifs.is_open())
    {
        throw std::runtime_error("Cannot open TBNN weights file: " + modelPath);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();

    JsonParser parser(text);
    const JsonVal root = parser.parse();
    if (root.type != JsonVal::Object)
    {
        throw std::runtime_error("TBNN JSON root must be an object");
    }

    if (const auto* v = root.get("model_name")) impl_->modelName = v->str;
    if (const auto* v = root.get("invariant_set")) impl_->invariantSet = v->str;
    if (const auto* v = root.get("scaling")) impl_->scaling = v->str;
    if (const auto* v = root.get("invariant_norm")) impl_->invariantNorm = v->str;
    if (const auto* v = root.get("activation")) impl_->activation = v->str;
    if (const auto* v = root.get("max_norm"); v && v->type == JsonVal::Number)
    {
        impl_->hasMaxNorm = true;
        impl_->maxNorm = v->num;
    }
    if (const auto* v = root.get("standardize")) impl_->standardize = v->b;
    if (const auto* v = root.get("expect_openfoam_grad")) impl_->expectOpenfoamGrad = v->b;
    if (const auto* v = root.get("c_mu")) impl_->cMu = v->num;
    if (const auto* v = root.get("min_log_var")) impl_->minLogVar = v->num;
    if (const auto* v = root.get("max_log_var")) impl_->maxLogVar = v->num;

    if (const auto* stats = root.get("feature_stats"); stats && stats->type == JsonVal::Object)
    {
        if (const auto* m = stats->get("mean")) impl_->featMean = extractVec1D(*m);
        if (const auto* s = stats->get("std")) impl_->featStd = extractVec1D(*s);
    }

#ifdef USE_RUST_KERNELS
    if (impl_->rustHandle) cfd_tbnn_free(impl_->rustHandle);
    impl_->rustHandle = cfd_tbnn_load(modelPath.c_str());
    if (!impl_->rustHandle)
    {
        throw std::runtime_error("cfd_tbnn_load failed on: " + modelPath);
    }
    impl_->isLoaded = true;
    return;
#endif

    impl_->members.clear();
    impl_->isSparta = false;
    if (impl_->modelName == "sparta_closure")
    {
        const JsonVal* sp = root.get("sparta");
        if (!sp || sp->type != JsonVal::Object)
        {
            throw std::runtime_error("Missing sparta object in sparta_closure JSON");
        }
        SpartaModel sm;
        if (const JsonVal* v = sp->get("max_poly_invariants")) sm.maxPolyInvariants = static_cast<int>(v->num);
        if (const JsonVal* v = sp->get("rk_clip_min")) sm.rkClipMin = v->num;
        if (const JsonVal* v = sp->get("rk_clip_max")) sm.rkClipMax = v->num;
        if (const JsonVal* v = sp->get("basis_indices"))
        {
            for (const auto& elem : v->arr) sm.basisIndices.push_back(static_cast<int>(elem.num));
        }
        if (const JsonVal* v = sp->get("exponents"))
        {
            for (const auto& row : v->arr)
            {
                std::vector<int> erow;
                for (const auto& e : row.arr) erow.push_back(static_cast<int>(e.num));
                sm.exponents.push_back(std::move(erow));
            }
        }
        if (const JsonVal* v = sp->get("boussinesq_anchor"))
        {
            for (std::size_t i = 0; i < std::min<std::size_t>(10, v->arr.size()); ++i)
            {
                sm.anchor[i] = v->arr[i].num;
            }
        }
        if (const JsonVal* v = sp->get("anisotropy_coeffs"))
        {
            for (const auto& row : v->arr)
            {
                sm.anisotropyCoeffs.push_back(extractVec1D(row));
            }
        }
        if (const JsonVal* v = sp->get("rk_coeffs"))
        {
            sm.rkCoeffs = extractVec1D(*v);
            for (double c : sm.rkCoeffs)
            {
                if (std::abs(c) > 1e-12)
                {
                    sm.hasRk = true;
                    break;
                }
            }
        }
        impl_->sparta = std::move(sm);
        impl_->isSparta = true;
        impl_->isLoaded = true;
        return;
    }

    const JsonVal* sd = root.get("state_dict");
    if (!sd || sd->type != JsonVal::Object)
    {
        if (impl_->modelName == "boussinesq")
        {
            SingleMemberNet b;
            b.kind = SingleMemberNet::Boussinesq;
            b.cMu = impl_->cMu;
            impl_->members.push_back(std::move(b));
            impl_->isLoaded = true;
            return;
        }
        throw std::runtime_error("Missing state_dict in TBNN weights JSON");
    }

    if (impl_->modelName == "ensemble_tbnn")
    {
        for (int m = 0; m < 64; ++m)
        {
            const std::string pfx = "members." + std::to_string(m) + ".";
            const bool hasResidual = (sd->get(pfx + "input_proj.weight") != nullptr);
            const bool hasLing = (sd->get(pfx + "backbone.0.weight") != nullptr);
            if (!hasResidual && !hasLing) break;
            const std::string memberKind = hasResidual ? "residual_tbnn" : "ling_tbnn";
            impl_->members.push_back(
                loadMember(*sd, memberKind, pfx, impl_->cMu, impl_->activation, impl_->minLogVar, impl_->maxLogVar)
            );
        }
        if (impl_->members.empty())
        {
            throw std::runtime_error("ensemble_tbnn has no members in state_dict");
        }
    }
    else
    {
        impl_->members.push_back(
            loadMember(*sd, impl_->modelName, "", impl_->cMu, impl_->activation, impl_->minLogVar, impl_->maxLogVar)
        );
    }

    impl_->isLoaded = true;
}

BatchStats TbnnEngine::predictBatch
(
    const std::vector<Mat3>& gradU,
    const std::vector<double>& k,
    const std::vector<double>& epsilon,
    const std::vector<Vec3>* gradP,
    const std::vector<Vec3>* gradK,
    bool enforceRealizability,
    std::vector<CellPrediction>& out,
    const std::vector<Vec3>* uMean
) const
{
    if (!impl_->isLoaded)
    {
        throw std::runtime_error("TbnnEngine::predictBatch called before load()");
    }
    const std::size_t n = gradU.size();
    out.resize(n);

    BatchStats stats{n, 0, 1e9, -1e9, 0.0};
    if (n == 0) return stats;

#ifdef USE_LIBTORCH
    if (impl_->useTorch)
    {
        auto opts = torch::TensorOptions().dtype(torch::kFloat64);
        torch::Tensor guT = torch::empty({static_cast<int64_t>(n), 3, 3}, opts);
        torch::Tensor kT = torch::empty({static_cast<int64_t>(n)}, opts);
        torch::Tensor eT = torch::empty({static_cast<int64_t>(n)}, opts);
        double* guPtr = guT.data_ptr<double>();
        double* kPtr = kT.data_ptr<double>();
        double* ePtr = eT.data_ptr<double>();
        for (std::size_t i = 0; i < n; ++i)
        {
            for (int c = 0; c < 9; ++c) guPtr[9 * i + c] = gradU[i][c];
            kPtr[i] = k[i];
            ePtr[i] = epsilon[i];
        }
        torch::NoGradGuard noGrad;
        auto tup = impl_->torchModule.forward({guT, kT, eT}).toTuple();
        torch::Tensor btT = tup->elements()[0].toTensor().to(torch::kFloat64).contiguous();
        torch::Tensor blT = tup->elements()[1].toTensor().to(torch::kFloat64).contiguous();
        torch::Tensor bnT = tup->elements()[2].toTensor().to(torch::kFloat64).contiguous();
        const double* btPtr = btT.data_ptr<double>();
        const double* blPtr = blT.data_ptr<double>();
        const double* bnPtr = bnT.data_ptr<double>();
        for (std::size_t i = 0; i < n; ++i)
        {
            for (int c = 0; c < 9; ++c)
            {
                out[i].bTotal[c] = btPtr[9 * i + c];
                out[i].bLinear[c] = blPtr[9 * i + c];
                out[i].bNonlinear[c] = bnPtr[9 * i + c];
            }
            out[i].g1 = -impl_->cMu;
            const Vec3 e = symmetricEigenvalues3x3(out[i].bTotal);
            stats.minEig = std::min(stats.minEig, e[2]);
            stats.maxEig = std::max(stats.maxEig, e[0]);
            stats.maxAbsTrace = std::max(stats.maxAbsTrace, std::abs(trace(out[i].bTotal)));
        }
        return stats;
    }
#endif

#ifdef USE_RUST_KERNELS
    if (!impl_->isSparta)
    {
    std::vector<double> guFlat(n * 9);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int c = 0; c < 9; ++c) guFlat[9 * i + c] = gradU[i][c];
    }
    std::vector<double> gpFlat, gkFlat, umFlat;
    const double* gpPtr = nullptr;
    const double* gkPtr = nullptr;
    const double* umPtr = nullptr;
    if (gradP)
    {
        gpFlat.resize(n * 3);
        for (std::size_t i = 0; i < n; ++i)
            for (int c = 0; c < 3; ++c) gpFlat[3 * i + c] = (*gradP)[i][c];
        gpPtr = gpFlat.data();
    }
    if (gradK)
    {
        gkFlat.resize(n * 3);
        for (std::size_t i = 0; i < n; ++i)
            for (int c = 0; c < 3; ++c) gkFlat[3 * i + c] = (*gradK)[i][c];
        gkPtr = gkFlat.data();
    }
    if (uMean)
    {
        umFlat.resize(n * 3);
        for (std::size_t i = 0; i < n; ++i)
            for (int c = 0; c < 3; ++c) umFlat[3 * i + c] = (*uMean)[i][c];
        umPtr = umFlat.data();
    }
    std::vector<double> bt(n * 9), bl(n * 9), bn(n * 9), g1(n), nut(n), sepi(n), salea(n);
    const int rc = cfd_tbnn_predict_batch_v2(
        impl_->rustHandle, n, guFlat.data(), k.data(), epsilon.data(),
        gpPtr, gkPtr, umPtr, enforceRealizability,
        bt.data(), bl.data(), bn.data(), g1.data(),
        nut.data(), sepi.data(), salea.data()
    );
    if (rc != 0) throw std::runtime_error("cfd_tbnn_predict_batch_v2 failed");
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int c = 0; c < 9; ++c)
        {
            out[i].bTotal[c] = bt[9 * i + c];
            out[i].bLinear[c] = bl[9 * i + c];
            out[i].bNonlinear[c] = bn[9 * i + c];
        }
        out[i].g1 = g1[i];
        out[i].nutEff = nut[i];
        out[i].sigmaEpi = sepi[i];
        out[i].sigmaAlea = salea[i];
        out[i].rkDimless = 0.0;
        const Vec3 e = symmetricEigenvalues3x3(out[i].bTotal);
        stats.minEig = std::min(stats.minEig, e[2]);
        stats.maxEig = std::max(stats.maxEig, e[0]);
        stats.maxAbsTrace = std::max(stats.maxAbsTrace, std::abs(trace(out[i].bTotal)));
    }
    return stats;
    }
#endif

    std::size_t nProjected = 0;
    double minEig = stats.minEig;
    double maxEig = stats.maxEig;
    double maxAbsTrace = stats.maxAbsTrace;

#ifdef _OPENMP
    #pragma omp parallel if(!impl_->isSparta) reduction(+:nProjected) reduction(min:minEig) reduction(max:maxEig, maxAbsTrace)
#endif
    {
        ScratchBuf buf;
        std::vector<double> feats;
        feats.reserve(47);
        const std::size_t nMembers = impl_->members.size();
        const double invM = (nMembers > 0) ? (1.0 / static_cast<double>(nMembers)) : 0.0;
        std::vector<Mat3> memberB(nMembers);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (std::size_t i = 0; i < n; ++i)
        {
            const Mat3 g = impl_->expectOpenfoamGrad ? transpose(gradU[i]) : gradU[i];
            const Mat3 gt = transpose(g);
            // Explicit incompressible trace removal in S matching decompose_velocity_gradient(..., enforce_traceless_s=True)
            const Mat3 s = deviatoric(scale(add(g, gt), 0.5));
            const Mat3 r = scale(sub(g, gt), 0.5);

            const double ki = std::max(k[i], kEps);
            const double ei = std::max(epsilon[i], kEps);

            Mat3 sh, rh;
            if (impl_->scaling == "wu2018")
            {
                const double invTau = ei / ki;
                sh = scale(s, 1.0 / std::max(frobNorm(s) + invTau, kEps));
                rh = scale(r, 1.0 / std::max(frobNorm(r) + invTau, kEps));
            }
            else
            {
                const double tau = ki / ei;
                sh = scale(s, tau);
                rh = scale(r, tau);
                if (impl_->hasMaxNorm && impl_->maxNorm > 0.0)
                {
                    const double ns = frobNorm(sh);
                    if (ns > impl_->maxNorm) sh = scale(sh, impl_->maxNorm / ns);
                    const double nr = frobNorm(rh);
                    if (nr > impl_->maxNorm) rh = scale(rh, impl_->maxNorm / nr);
                }
            }

            const auto basis = popeBasis(sh, rh);
            if (impl_->invariantSet == "wu47")
            {
                const Vec3 gp = gradP ? (*gradP)[i] : Vec3{0.0, 0.0, 0.0};
                const Vec3 gk = gradK ? (*gradK)[i] : Vec3{0.0, 0.0, 0.0};
                const double gpNorm = std::sqrt(gp[0]*gp[0] + gp[1]*gp[1] + gp[2]*gp[2]);
                const double gkNorm = std::sqrt(gk[0]*gk[0] + gk[1]*gk[1] + gk[2]*gk[2]);
                const double turbAccel = ei / std::sqrt(ki);
                double pScaleTerm = turbAccel;
                if (uMean)
                {
                    const Vec3& u = (*uMean)[i];
                    const double c0 = g[0]*u[0] + g[1]*u[1] + g[2]*u[2];
                    const double c1 = g[3]*u[0] + g[4]*u[1] + g[5]*u[2];
                    const double c2 = g[6]*u[0] + g[7]*u[1] + g[8]*u[2];
                    pScaleTerm = std::max(std::sqrt(c0*c0 + c1*c1 + c2*c2), 1e-6 * turbAccel);
                }
                const double pScale = std::max(gpNorm + pScaleTerm, kEps);
                const double kScale = std::max(gkNorm + turbAccel, kEps);
                const Mat3 ap = antisymmFromVec({gp[0] / pScale, gp[1] / pScale, gp[2] / pScale});
                const Mat3 ak = antisymmFromVec({gk[0] / kScale, gk[1] / kScale, gk[2] / kScale});
                const auto inv47 = wu47Invariants(sh, rh, ap, ak);
                feats.assign(inv47.begin(), inv47.end());
            }
            else
            {
                const auto inv5 = popeInvariants(sh, rh);
                feats.assign(inv5.begin(), inv5.end());
            }

            // Invariant normalization
            if (impl_->invariantNorm == "rational")
            {
                for (double& x : feats) x = x / (1.0 + std::abs(x));
            }
            else if (impl_->invariantNorm == "signed_log")
            {
                for (double& x : feats) x = (x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0)) * std::log1p(std::abs(x));
            }

            // Standardization with PHYSICS_RULES.md degenerate std sanitization (std <= 1e-6 -> 1.0)
            if (impl_->standardize && impl_->featMean.size() == feats.size()
                && impl_->featStd.size() == feats.size())
            {
                for (std::size_t j = 0; j < feats.size(); ++j)
                {
                    const double sd = (impl_->featStd[j] <= 1e-6) ? 1.0 : impl_->featStd[j];
                    feats[j] = (feats[j] - impl_->featMean[j]) / sd;
                }
            }

            // Per-member inference, realizability projection, and Bessel-corrected UQ decomposition
            Mat3 bTot = zeroMat();
            double g1Mean = 0.0;
            double sigmaEpi = 0.0;
            double sigmaAlea = 0.0;
            double rkDimless = 0.0;
            bool cellProjected = false;

            if (impl_->isSparta)
            {
                const auto [gSp, rkSp] = impl_->sparta.evaluate(feats);
                g1Mean = gSp[0];
                rkDimless = rkSp;
                for (int t = 0; t < 10; ++t)
                {
                    bTot = add(bTot, scale(basis[t], gSp[t]));
                }
                if (enforceRealizability)
                {
                    bool proj = false;
                    bTot = projectRealizable(bTot, &proj);
                    if (proj) cellProjected = true;
                }
                else
                {
                    bTot = deviatoric(symmPart(bTot));
                }
                if (cellProjected) ++nProjected;
            }
            else
            {
                double aleaVarAcc = 0.0;
                bool anyAlea = false;
                for (std::size_t m = 0; m < nMembers; ++m)
                {
                    const auto [gm, lv] = impl_->members[m].predictCoeffsAndLogVar(feats, buf);
                    g1Mean += gm[0];
                    Mat3 bm = zeroMat();
                    for (int t = 0; t < 10; ++t)
                    {
                        bm = add(bm, scale(basis[t], gm[t]));
                    }
                    if (enforceRealizability)
                    {
                        bool proj = false;
                        bm = projectRealizable(bm, &proj);
                        if (proj) cellProjected = true;
                    }
                    else
                    {
                        bm = deviatoric(symmPart(bm));
                    }
                    memberB[m] = bm;
                    bTot = add(bTot, bm);
                    if (impl_->members[m].hasLogVarHead)
                    {
                        aleaVarAcc += std::exp(lv);
                        anyAlea = true;
                    }
                }
                bTot = scale(bTot, invM);
                g1Mean *= invM;
                if (cellProjected) ++nProjected;

                if (nMembers >= 2)
                {
                    double epiVarSum = 0.0;
                    for (std::size_t m = 0; m < nMembers; ++m)
                    {
                        for (int c = 0; c < 9; ++c)
                        {
                            const double d = memberB[m][c] - bTot[c];
                            epiVarSum += d * d;
                        }
                    }
                    const double epiVarMean = epiVarSum / (9.0 * static_cast<double>(nMembers - 1));
                    sigmaEpi = std::sqrt(std::max(epiVarMean, 1e-16));
                }
                sigmaAlea = anyAlea
                    ? std::sqrt(std::max(aleaVarAcc * invM, 1e-16))
                    : 0.0;
            }

            // Stress-conserving implicit/explicit split: when g1 >= 0 (anti-diffusive),
            // move g1*T^(1) into explicit bNonlin so bLin + bNonlin == bTot identically.
            const Mat3 bLin = (g1Mean < 0.0) ? scale(basis[0], g1Mean) : zeroMat();
            const Mat3 bNonlin = sub(bTot, bLin);
            const double nutVal = computeEffectiveNuT(g1Mean, gradU[i], ki, ei, 0.0, 1e6);
            out[i] = {bTot, bLin, bNonlin, g1Mean, nutVal, sigmaEpi, sigmaAlea, rkDimless};

            const Vec3 e = symmetricEigenvalues3x3(bTot);
            minEig = std::min(minEig, e[2]);
            maxEig = std::max(maxEig, e[0]);
            maxAbsTrace = std::max(maxAbsTrace, std::abs(trace(bTot)));
        }
    }

    stats.nProjected = nProjected;
    stats.minEig = minEig;
    stats.maxEig = maxEig;
    stats.maxAbsTrace = maxAbsTrace;
    return stats;
}

} // End namespace tbnn
} // End namespace Foam
