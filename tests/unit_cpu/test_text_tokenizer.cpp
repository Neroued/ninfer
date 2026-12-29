#include "ninfer/json/json.h"
#include "ninfer/text/tokenizer.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using ninfer::json::Doc;
using ninfer::json::Val;
using ninfer::text::ByteSpan;
using ninfer::text::EncodeOptions;
using ninfer::text::Tokenizer;

// qwen byte alphabet, vocabulary IDs and merge order for the selected golden inputs.
constexpr std::string_view qwen_asset = R"asset(
{"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split",
"pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,
"use_regex":false}]},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,
"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,
"use_regex":false},"added_tokens":[{"id":248044,"content":"<|endoftext|>","single_word":false,"lstrip":false,
"rstrip":false,"normalized":false,"special":true}],"model":{"type":"BPE","dropout":null,"unk_token":null,
"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
"vocab":{"!":0,"\"":1,"#":2,"$":3,"%":4,"&":5,"'":6,"(":7,")":8,"*":9,"+":10,",":11,"-":12,".":13,
"/":14,"0":15,"1":16,"2":17,"3":18,"4":19,"5":20,"6":21,"7":22,"8":23,"9":24,":":25,";":26,"<":27,
"=":28,">":29,"?":30,"@":31,"A":32,"B":33,"C":34,"D":35,"E":36,"F":37,"G":38,"H":39,"I":40,"J":41,
"K":42,"L":43,"M":44,"N":45,"O":46,"P":47,"Q":48,"R":49,"S":50,"T":51,"U":52,"V":53,"W":54,"X":55,
"Y":56,"Z":57,"[":58,"\\":59,"]":60,"^":61,"_":62,"`":63,"a":64,"b":65,"c":66,"d":67,"e":68,"f":69,
"g":70,"h":71,"i":72,"j":73,"k":74,"l":75,"m":76,"n":77,"o":78,"p":79,"q":80,"r":81,"s":82,"t":83,
"u":84,"v":85,"w":86,"x":87,"y":88,"z":89,"{":90,"|":91,"}":92,"~":93,"¡":94,"¢":95,"£":96,"¤":97,
"¥":98,"¦":99,"§":100,"¨":101,"©":102,"ª":103,"«":104,"¬":105,"®":106,"¯":107,"°":108,"±":109,"²":110,
"³":111,"´":112,"µ":113,"¶":114,"·":115,"¸":116,"¹":117,"º":118,"»":119,"¼":120,"½":121,"¾":122,"¿":123,
"À":124,"Á":125,"Â":126,"Ã":127,"Ä":128,"Å":129,"Æ":130,"Ç":131,"È":132,"É":133,"Ê":134,"Ë":135,"Ì":136,
"Í":137,"Î":138,"Ï":139,"Ð":140,"Ñ":141,"Ò":142,"Ó":143,"Ô":144,"Õ":145,"Ö":146,"×":147,"Ø":148,"Ù":149,
"Ú":150,"Û":151,"Ü":152,"Ý":153,"Þ":154,"ß":155,"à":156,"á":157,"â":158,"ã":159,"ä":160,"å":161,"æ":162,
"ç":163,"è":164,"é":165,"ê":166,"ë":167,"ì":168,"í":169,"î":170,"ï":171,"ð":172,"ñ":173,"ò":174,"ó":175,
"ô":176,"õ":177,"ö":178,"÷":179,"ø":180,"ù":181,"ú":182,"û":183,"ü":184,"ý":185,"þ":186,"ÿ":187,"Ā":188,
"ā":189,"Ă":190,"ă":191,"Ą":192,"ą":193,"Ć":194,"ć":195,"Ĉ":196,"ĉ":197,"Ċ":198,"ċ":199,"Č":200,"č":201,
"Ď":202,"ď":203,"Đ":204,"đ":205,"Ē":206,"ē":207,"Ĕ":208,"ĕ":209,"Ė":210,"ė":211,"Ę":212,"ę":213,"Ě":214,
"ě":215,"Ĝ":216,"ĝ":217,"Ğ":218,"ğ":219,"Ġ":220,"ġ":221,"Ģ":222,"ģ":223,"Ĥ":224,"ĥ":225,"Ħ":226,"ħ":227,
"Ĩ":228,"ĩ":229,"Ī":230,"ī":231,"Ĭ":232,"ĭ":233,"Į":234,"į":235,"İ":236,"ı":237,"Ĳ":238,"ĳ":239,"Ĵ":240,
"ĵ":241,"Ķ":242,"ķ":243,"ĸ":244,"Ĺ":245,"ĺ":246,"Ļ":247,"ļ":248,"Ľ":249,"ľ":250,"Ŀ":251,"ŀ":252,"Ł":253,
"ł":254,"Ń":255,"in":258,"en":268,"or":269,"ar":277,"Ġw":288,"Ġo":296,"el":300,"nd":302,"ex":325,
"Ġ<":361,"ab":365,"lo":379,"end":400,"ext":419,"Ġor":466,"ld":497,"ord":526,"ell":598,"ll":636,"ary":640,
"te":647,"ft":703,"ry":856,"Ã©":933,"of":1020,"wo":1090,"text":1272,"orld":1337,"He":1465,"ï¼":1486,
"Ġworld":1814,"ina":2141,"xt":2180,"rl":2304,"do":2887,"inary":3180,"na":3267,"ï¼Į":3709,"Ġwor":3963,
"ello":4638,"ordin":5798,"Ġord":5824,"ï¼ģ":6115,"rd":6295,"di":8317,"endo":8426,"bc":8635,"Hello":9419,
"abc":13290,"inar":13367,"oft":13713,"world":14194,"Ġordinary":18541,"ordinary":20388,"Ġwo":22996,
"Hel":31628,"tex":32241,"ķĮ":45799,"Ġordin":47021,"wor":48037,"nar":49916,"fte":61182,"din":70337,
"Hell":77526,"Ġ<|":79790,"ndo":86144,"ä¸":95724,"ä½":95735,"å¥":95785,"å¥½":95887,"ä½ł":95933,"çķ":96064,
"ä¸ĸ":96278,"çķĮ":96418,"ä¸ĸçķĮ":96748,"ä½łå¥½":109266,"ordi":184744},"merges":[["i","n"],["e","n"],
["o","r"],["a","r"],["Ġ","w"],["Ġ","o"],["e","l"],["n","d"],["e","x"],["Ġ","<"],["a","b"],["l","o"],
["en","d"],["ex","t"],["Ġ","or"],["l","d"],["or","d"],["el","l"],["l","l"],["ar","y"],["t","e"],["f",
"t"],["r","y"],["Ã","©"],["o","f"],["w","o"],["t","ext"],["or","ld"],["H","e"],["ï","¼"],["Ġw","orld"],
["in","a"],["x","t"],["r","l"],["d","o"],["in","ary"],["n","a"],["ï¼","Į"],["Ġw","or"],["el","lo"],
["ord","in"],["Ġor","d"],["ï¼","ģ"],["r","d"],["d","i"],["end","o"],["b","c"],["H","ello"],["ab",
"c"],["in","ar"],["o","ft"],["w","orld"],["Ġord","inary"],["ord","inary"],["Ġw","o"],["H","el"],["t",
"ex"],["ķ","Į"],["Ġord","in"],["w","or"],["n","ar"],["f","te"],["d","in"],["H","ell"],["Ġ<","|"],
["nd","o"],["ä","¸"],["ä","½"],["å","¥"],["å¥","½"],["ä½","ł"],["ç","ķ"],["ä¸","ĸ"],["ç","ķĮ"],["ä¸ĸ",
"çķĮ"],["ä½ł","å¥½"],["ord","i"]]}}
)asset";

constexpr std::string_view qwen_config = R"asset(
{"added_tokens_decoder":{"248044":{"content":"<|endoftext|>","lstrip":false,"normalized":false,"rstrip":false,
"single_word":false,"special":true}}}
)asset";

// glm byte alphabet, vocabulary IDs and merge order for the selected golden inputs.
constexpr std::string_view glm_asset = R"asset(
{"normalizer":null,"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,
"use_regex":false}]},"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
"post_processor":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},
"added_tokens":[{"id":154820,"content":"<|endoftext|>","single_word":false,"lstrip":false,"rstrip":false,
"normalized":false,"special":true}],"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,
"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true,"vocab":{"!":0,
"\"":1,"#":2,"$":3,"%":4,"&":5,"'":6,"(":7,")":8,"*":9,"+":10,",":11,"-":12,".":13,"/":14,"0":15,
"1":16,"2":17,"3":18,"4":19,"5":20,"6":21,"7":22,"8":23,"9":24,":":25,";":26,"<":27,"=":28,">":29,
"?":30,"@":31,"A":32,"B":33,"C":34,"D":35,"E":36,"F":37,"G":38,"H":39,"I":40,"J":41,"K":42,"L":43,
"M":44,"N":45,"O":46,"P":47,"Q":48,"R":49,"S":50,"T":51,"U":52,"V":53,"W":54,"X":55,"Y":56,"Z":57,
"[":58,"\\":59,"]":60,"^":61,"_":62,"`":63,"a":64,"b":65,"c":66,"d":67,"e":68,"f":69,"g":70,"h":71,
"i":72,"j":73,"k":74,"l":75,"m":76,"n":77,"o":78,"p":79,"q":80,"r":81,"s":82,"t":83,"u":84,"v":85,
"w":86,"x":87,"y":88,"z":89,"{":90,"|":91,"}":92,"~":93,"¡":94,"¢":95,"£":96,"¤":97,"¥":98,"¦":99,
"§":100,"¨":101,"©":102,"ª":103,"«":104,"¬":105,"®":106,"¯":107,"°":108,"±":109,"²":110,"³":111,"´":112,
"µ":113,"¶":114,"·":115,"¸":116,"¹":117,"º":118,"»":119,"¼":120,"½":121,"¾":122,"¿":123,"À":124,"Á":125,
"Â":126,"Ã":127,"Ä":128,"Å":129,"Æ":130,"Ç":131,"È":132,"É":133,"Ê":134,"Ë":135,"Ì":136,"Í":137,"Î":138,
"Ï":139,"Ð":140,"Ñ":141,"Ò":142,"Ó":143,"Ô":144,"Õ":145,"Ö":146,"×":147,"Ø":148,"Ù":149,"Ú":150,"Û":151,
"Ü":152,"Ý":153,"Þ":154,"ß":155,"à":156,"á":157,"â":158,"ã":159,"ä":160,"å":161,"æ":162,"ç":163,"è":164,
"é":165,"ê":166,"ë":167,"ì":168,"í":169,"î":170,"ï":171,"ð":172,"ñ":173,"ò":174,"ó":175,"ô":176,"õ":177,
"ö":178,"÷":179,"ø":180,"ù":181,"ú":182,"û":183,"ü":184,"ý":185,"þ":186,"ÿ":187,"Ā":188,"ā":189,"Ă":190,
"ă":191,"Ą":192,"ą":193,"Ć":194,"ć":195,"Ĉ":196,"ĉ":197,"Ċ":198,"ċ":199,"Č":200,"č":201,"Ď":202,"ď":203,
"Đ":204,"đ":205,"Ē":206,"ē":207,"Ĕ":208,"ĕ":209,"Ė":210,"ė":211,"Ę":212,"ę":213,"Ě":214,"ě":215,"Ĝ":216,
"ĝ":217,"Ğ":218,"ğ":219,"Ġ":220,"ġ":221,"Ģ":222,"ģ":223,"Ĥ":224,"ĥ":225,"Ħ":226,"ħ":227,"Ĩ":228,"ĩ":229,
"Ī":230,"ī":231,"Ĭ":232,"ĭ":233,"Į":234,"į":235,"İ":236,"ı":237,"Ĳ":238,"ĳ":239,"Ĵ":240,"ĵ":241,"Ķ":242,
"ķ":243,"ĸ":244,"Ĺ":245,"ĺ":246,"Ļ":247,"ļ":248,"Ľ":249,"ľ":250,"Ŀ":251,"ŀ":252,"Ł":253,"ł":254,"Ń":255,
"in":258,"en":268,"or":269,"ar":277,"Ġw":289,"Ġo":297,"el":301,"nd":303,"ex":327,"Ġ<":366,"ab":370,
"lo":385,"end":408,"ext":427,"Ġor":476,"ld":507,"ord":539,"ell":613,"ll":654,"ary":658,"te":665,"ft":723,
"ry":884,"Ã©":963,"of":1055,"wo":1126,"text":1318,"orld":1385,"He":1519,"ï¼":1540,"Ġworld":1879,"ina":2210,
"xt":2252,"rl":2381,"do":2982,"inary":3287,"na":3376,"ä¸":3490,"ï¼Į":3837,"Ġwor":4099,"ello":4791,
"ordin":5986,"Ġord":6013,"ï¼ģ":6313,"rd":6498,"ä½":8518,"di":8578,"endo":8690,"bc":8901,"Hello":9703,
"abc":13674,"inar":13753,"oft":14109,"world":14605,"Ġordinary":19083,"ordinary":20984,"Ġwo":23672,
"å¥":27006,"Hel":32561,"tex":33184,"çķ":38887,"ķĮ":47086,"Ġordin":48338,"wor":49392,"nar":51317,"Ìģ":53481,
"fte":62869,"din":72251,"Hell":79647,"Ġ<|":81959,"ndo":88474,"å¥½":98384,"ä½ł":98406,"ä¸ĸ":98647,
"çķĮ":98736,"12":98886,"ä¸ĸçķĮ":99011,"23":99619,"45":100461,"34":101135,"56":101917,"67":102952,
"123":108714,"ä½łå¥½":109377,"ordi":141409},"merges":[["i","n"],["e","n"],["o","r"],["a","r"],["Ġ",
"w"],["Ġ","o"],["e","l"],["n","d"],["e","x"],["Ġ","<"],["a","b"],["l","o"],["e","nd"],["en","d"],
["e","xt"],["ex","t"],["Ġ","or"],["Ġo","r"],["l","d"],["o","rd"],["or","d"],["e","ll"],["el","l"],
["l","l"],["a","ry"],["ar","y"],["t","e"],["f","t"],["r","y"],["Ã","©"],["o","f"],["w","o"],["t",
"ext"],["te","xt"],["tex","t"],["or","ld"],["H","e"],["ï","¼"],["Ġ","world"],["Ġw","orld"],["Ġwor",
"ld"],["i","na"],["in","a"],["x","t"],["r","l"],["d","o"],["in","ary"],["ina","ry"],["inar","y"],
["n","a"],["ä","¸"],["ï¼","Į"],["Ġ","wor"],["Ġw","or"],["Ġwo","r"],["el","lo"],["ell","o"],["or",
"din"],["ord","in"],["ordi","n"],["Ġ","ord"],["Ġo","rd"],["Ġor","d"],["ï¼","ģ"],["r","d"],["ä","½"],
["d","i"],["e","ndo"],["en","do"],["end","o"],["b","c"],["H","ello"],["Hel","lo"],["Hell","o"],["a",
"bc"],["ab","c"],["i","nar"],["in","ar"],["ina","r"],["o","ft"],["of","t"],["w","orld"],["wor","ld"],
["Ġ","ordinary"],["Ġord","inary"],["Ġordin","ary"],["ord","inary"],["ordin","ary"],["Ġ","wo"],["Ġw",
"o"],["å","¥"],["H","el"],["He","l"],["t","ex"],["te","x"],["ç","ķ"],["ķ","Į"],["Ġ","ordin"],["Ġor",
"din"],["Ġord","in"],["w","or"],["wo","r"],["n","ar"],["na","r"],["Ì","ģ"],["f","te"],["ft","e"],
["d","in"],["di","n"],["H","ell"],["He","ll"],["Hel","l"],["Ġ<","|"],["n","do"],["nd","o"],["å¥",
"½"],["ä½","ł"],["ä¸","ĸ"],["ç","ķĮ"],["çķ","Į"],["1","2"],["ä¸ĸ","çķĮ"],["2","3"],["4","5"],["3",
"4"],["5","6"],["6","7"],["1","23"],["12","3"],["ä½ł","å¥½"],["or","di"],["ord","i"]]}}
)asset";

constexpr std::string_view glm_config = R"asset(
{"added_tokens_decoder":{}}
)asset";

std::string read_fixture(std::string_view name) {
    std::ifstream file(std::filesystem::path(NINFER_TEST_FIXTURES_DIR) / name, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot read tokenizer golden fixture " + std::string(name));
    return {std::istreambuf_iterator<char>(file), {}};
}

template <class Integer>
std::vector<Integer> integers(Val array) {
    std::vector<Integer> result;
    if (array)
        for (auto value : array.array()) result.push_back(static_cast<Integer>(value.as_u64()));
    return result;
}

bool selected_golden(Val input) {
    constexpr std::array<std::string_view, 10> texts{
        "",
        "Hello, world!",
        "abc",
        "1234567",
        "e\u0301x",
        "\u00e9",
        std::string_view("x\0y", 3),
        "\u4f60\u597d\uff0c\u4e16\u754c\uff01Hello, world!",
        "\U0010ffff",
        "<|endoftext|>",
    };
    const auto text = input.at("text").as_string();
    for (auto candidate : texts)
        if (text == candidate) return true;
    return input.contains("literal_spans");
}

TEST_CASE("Qwen and GLM tokenizer contracts match checked-in golden rows") {
    struct Fixture {
        std::string_view filename;
        std::string_view asset;
        std::string_view config;
    };

    constexpr Fixture fixtures[]{
        {"qwen-tokenizer.json", qwen_asset, qwen_config},
        {"glm5next-tokenizer.json", glm_asset, glm_config},
    };
    for (const auto& fixture : fixtures) {
        CAPTURE(fixture.filename);
        const auto doc = Doc::parse(read_fixture(fixture.filename));
        const Tokenizer tokenizer({fixture.asset, fixture.config});
        std::size_t cases = 0;
        for (auto row : doc.root().at("cases").array()) {
            auto input = row.at("input");
            if (!selected_golden(input)) continue;
            ++cases;
            const auto text     = input.at("text").as_string();
            const auto offsets  = integers<std::size_t>(input.find("boundaries"));
            const auto expected = row.at("expected");
            CAPTURE(text);
            CAPTURE(cases);
            std::vector<ByteSpan> literal;
            if (const auto spans = input.find("literal_spans"))
                for (auto span : spans.array())
                    literal.push_back({span.at(0).as_u64(), span.at(1).as_u64()});
            EncodeOptions options{.parse_added_tokens =
                                      input.find("parse_added_tokens").try_bool().value_or(true)};
            const auto actual = tokenizer.encode_with_boundaries(text, offsets, options, literal);
            const auto ids    = integers<int>(expected.at("ids"));
            CHECK(actual.input_ids == ids);
            if (literal.empty()) CHECK(tokenizer.encode(text, options) == ids);
            CHECK(tokenizer.decode(actual.input_ids) == expected.at("decoded").as_string());
            CHECK(tokenizer.decode(actual.input_ids,
                                   {.skip_special_tokens = true, .stop_token_ids = {}}) ==
                  expected.at("skip_special").as_string());
            REQUIRE(actual.boundaries.size() == expected.at("boundaries").size());
            std::size_t i = 0;
            for (auto value : expected.at("boundaries").array()) {
                const auto& boundary = actual.boundaries[i++];
                CHECK(boundary.exact_frontier == value.at("exact").try_u64());
                CHECK(boundary.stable_frontier == value.at("stable").as_u64());
            }
            const auto limited = expected.at("limited").array();
            const auto limits  = integers<std::size_t>(input.find("limits"));
            REQUIRE(limited.size() == limits.size());
            i = 0;
            for (auto ids : limited) {
                options.max_tokens = limits[i++];
                CHECK(tokenizer.encode_with_boundaries(text, {}, options, literal).input_ids ==
                      integers<int>(ids));
            }
        }
        CHECK(cases >= 20);
        for (const auto bytes : {std::string_view("\x80"), std::string_view("\xc3")}) {
            CHECK_THROWS_AS(tokenizer.encode(bytes), std::invalid_argument);
        }
        const std::array invalid_byte_token{222};
        CHECK(tokenizer.decode_token_bytes(invalid_byte_token.front()) == std::string_view("\x80"));
        CHECK_THROWS_AS(tokenizer.decode(invalid_byte_token), std::invalid_argument);
    }
}

TEST_CASE("Segmented tokenization isolates BPE and rebases byte markers across a shared budget") {
    const Tokenizer tokenizer({qwen_asset, qwen_config});
    const std::vector<std::size_t> offsets{5, 0, 2, 1, 3, 6, 3};
    const auto plain = tokenizer.encode_segmented_with_boundaries("abcabx", offsets, {});
    CHECK(plain.input_ids == std::vector<int>{13290, 365, 87});
    REQUIRE(plain.boundaries.size() == offsets.size());
    CHECK_FALSE(plain.boundaries[3].exact_frontier.has_value());

    // "a" | "bc" | "abx": the marker after "ab" is exact but not word-stable.
    const std::vector<std::size_t> cuts{3, 1, 6, 0, 3};
    const auto split = tokenizer.encode_segmented_with_boundaries("abcabx", offsets, cuts);
    const std::vector<int> ids{64, 8635, 365, 87};
    CHECK(split.input_ids == ids);
    const std::vector<std::optional<std::size_t>> exact{3, 0, std::nullopt, 1, 2, 4, 2};
    const std::vector<std::size_t> stable{2, 0, 1, 1, 2, 4, 2};
    REQUIRE(split.boundaries.size() == offsets.size());
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        CAPTURE(i);
        CHECK(split.boundaries[i].exact_frontier == exact[i]);
        CHECK(split.boundaries[i].stable_frontier == stable[i]);
    }
    for (std::size_t limit = 0; limit <= ids.size(); ++limit) {
        CAPTURE(limit);
        const auto limited = tokenizer.encode_segmented_with_boundaries("abcabx", offsets, cuts,
                                                                        {.max_tokens = limit});
        CHECK(limited.input_ids == std::vector<int>(ids.begin(), ids.begin() + limit));
        if (limit > 2) CHECK(limited.boundaries[4].exact_frontier == 2);
        CHECK_FALSE(limited.boundaries[5].exact_frontier.has_value());
    }

    const std::vector<std::size_t> invalid{7};
    CHECK_THROWS_AS(tokenizer.encode_segmented_with_boundaries("abcabx", invalid, cuts),
                    std::out_of_range);
    CHECK_THROWS_AS(tokenizer.encode_segmented_with_boundaries("abcabx", offsets, invalid),
                    std::out_of_range);
    const std::array overlap{ByteSpan{0, 4}, ByteSpan{3, 6}};
    CHECK_THROWS_AS(tokenizer.encode_segmented_with_boundaries("abcabx", {}, cuts, {}, overlap),
                    std::invalid_argument);
}

TEST_CASE(
    "Segmented literals suppress injected controls without disabling adjacent control tokens") {
    const Tokenizer tokenizer({qwen_asset, qwen_config});
    const std::string control = "<|endoftext|>";
    const auto n              = control.size();
    const std::string prompt  = control + control + control;
    const std::array literal{ByteSpan{n, 2 * n}};
    const std::array cuts{n, 2 * n};
    const std::array markers{n + 1, 2 * n, 2 * n + 1};
    const auto ordinary = tokenizer.encode(control, {.parse_added_tokens = false});
    auto expected       = ordinary;
    expected.insert(expected.begin(), 248044);
    expected.push_back(248044);
    for (const auto& boundaries : {std::vector<std::size_t>{}, {n, 2 * n}, {n - 1, 2 * n + 1}}) {
        const auto encoded =
            tokenizer.encode_segmented_with_boundaries(prompt, markers, boundaries, {}, literal);
        if (boundaries.empty() || boundaries.front() == n) {
            CHECK(encoded.input_ids == expected);
            REQUIRE(encoded.boundaries.size() == markers.size());
            CHECK(encoded.boundaries[1].exact_frontier == ordinary.size() + 1);
            CHECK_FALSE(encoded.boundaries[2].exact_frontier.has_value());
            CHECK(encoded.boundaries[2].stable_frontier == ordinary.size() + 1);
        } else {
            CHECK(std::count(encoded.input_ids.begin(), encoded.input_ids.end(), 248044) == 0);
        }
    }
    const auto disabled = tokenizer.encode_segmented_with_boundaries(
        prompt, {}, cuts, {.parse_added_tokens = false}, literal);
    CHECK(std::count(disabled.input_ids.begin(), disabled.input_ids.end(), 248044) == 0);
    CHECK(tokenizer.decode(disabled.input_ids) == prompt);
}

} // namespace

TEST_CASE("Utf8IncrementalDecoder handles split CJK/emoji byte-by-byte and malformed bytes without throwing") {
    ninfer::text::Utf8IncrementalDecoder dec;
    const std::string text = "Hello 你好世界 🚀🎉!";
    std::string reassembled;
    for (char c : text) {
        reassembled.append(dec.feed_bytes(std::string_view(&c, 1)));
    }
    reassembled.append(dec.finish());
    CHECK(reassembled == text);
    CHECK(!dec.has_pending_bytes());

    // Truncated 3-byte UTF-8 sequence at EOF flushes U+FFFD without throwing.
    ninfer::text::Utf8IncrementalDecoder trunc;
    CHECK(trunc.feed_bytes("\xE4\xBD").empty());
    CHECK(trunc.has_pending_bytes());
    CHECK(trunc.finish() == "\xEF\xBF\xBD");

    // Invalid lead byte / stray continuation recovers cleanly without throwing.
    ninfer::text::Utf8IncrementalDecoder bad;
    const std::string rec = bad.feed_bytes(std::string_view("\x80" "ok", 3)) + bad.finish();
    CHECK(rec == "\xEF\xBF\xBDok");
}

TEST_CASE("Tokenizer supports O200k and DeepSeek 4-stage Sequence pre_tokenizer") {
    const auto make_byte_vocab = []() {
        std::string vocab;
        const std::vector<std::uint32_t> cp_map = []() {
            std::vector<std::uint32_t> out(256, 0);
            std::uint32_t extra = 256;
            for (int b = 0; b < 256; ++b) {
                const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
                out[static_cast<std::size_t>(b)] = direct ? static_cast<std::uint32_t>(b) : extra++;
            }
            return out;
        }();
        auto to_utf8 = [](std::uint32_t cp) {
            std::string s;
            if (cp < 0x80) s.push_back(static_cast<char>(cp));
            else {
                s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            return s;
        };
        for (int b = 0; b < 256; ++b) {
            if (b > 0) vocab += ",";
            std::string sym = to_utf8(cp_map[static_cast<std::size_t>(b)]);
            std::string esc;
            for (char c : sym) {
                if (c == '"' || c == '\\') esc.push_back('\\');
                esc.push_back(c);
            }
            vocab += "\"" + esc + "\":" + std::to_string(b);
        }
        return vocab;
    };
    const std::string vocab_json = make_byte_vocab();

    // 1. DeepSeek 4-stage Sequence: [Split(digits), Split(CJK), Split(word), ByteLevel]
    const std::string ds_json = R"({"normalizer":null,"added_tokens":[],"model":{"type":"BPE","vocab":{)" + vocab_json + R"(},"merges":[]},)"
        R"("pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
        R"({"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},)"
        R"({"type":"Split","pattern":{"Regex":"[\\u4e00-\\u9fff]+"},"behavior":"Isolated","invert":false},)"
        R"({"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|\\s+"},"behavior":"Isolated","invert":false},)"
        R"({"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},)"
        R"("decoder":{"type":"ByteLevel"}})";
    const auto ds_tok = ninfer::text::Tokenizer({ds_json, "{}"});
    const std::string sample = "DeepSeek2026测试🚀";
    const auto ids           = ds_tok.encode(sample);
    CHECK(!ids.empty());
    CHECK(ds_tok.decode(ids) == sample);

    auto with_sequence = ds_json;
    with_sequence.replace(with_sequence.find("null"), 4, R"({"type":"Sequence","normalizers":[]})");
    const ninfer::text::Tokenizer identity({with_sequence, "{}"});
    CHECK(identity.encode("e\u0301") == ds_tok.encode("e\u0301"));
    with_sequence.replace(with_sequence.find("[]"), 2, R"([{"type":"NFC"}])");
    CHECK_THROWS_AS((ninfer::text::Tokenizer({with_sequence, "{}"})), std::invalid_argument);

    // Stream byte-level BPE tokens through Utf8IncrementalDecoder (every CJK/emoji char is split across 3..4 tokens!).
    ninfer::text::Utf8IncrementalDecoder inc;
    std::string streamed;
    for (int id : ids) streamed.append(inc.feed_token(ds_tok, id));
    streamed.append(inc.finish());
    CHECK(streamed == sample);

    // 2. O200k split pattern
    const std::string o200k_json = R"({"normalizer":null,"added_tokens":[],"model":{"type":"BPE","vocab":{)" + vocab_json + R"(},"merges":[]},)"
        R"("pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
        R"({"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},)"
        R"({"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},)"
        R"("decoder":{"type":"ByteLevel"}})";
    const auto o200k_tok = ninfer::text::Tokenizer({o200k_json, "{}"});
    const auto oids      = o200k_tok.encode("It's 123456\n  hello!");
    CHECK(o200k_tok.decode(oids) == "It's 123456\n  hello!");

    // 3. LetterDigit1 split pattern (MiniCPM-o 5.5 / Qwen2 style: \p{L}+, single \p{N}, no \p{M})
    const std::string ld1_json = R"({"normalizer":null,"added_tokens":[],"model":{"type":"BPE","vocab":{)" + vocab_json + R"(},"merges":[]},)"
        R"("pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
        R"({"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},)"
        R"({"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},)"
        R"("decoder":{"type":"ByteLevel"}})";
    const auto ld1_tok = ninfer::text::Tokenizer({ld1_json, "{}"});
    const auto ld1_ids = ld1_tok.encode("It's 2026! e\u0301");
    CHECK(ld1_tok.decode(ld1_ids) == "It's 2026! e\u0301");
}

TEST_CASE("Control token declarations may repeat an identical base vocabulary mapping") {
    using ninfer::json::MutDoc;
    const auto load = [](bool config_entry, std::string_view normalizer, int id,
                         std::string_view content, bool duplicate = false) {
        auto data       = MutDoc::parse(glm_asset);
        auto cfg        = MutDoc::parse(glm_config);
        const auto root = data.root();
        data.obj_put(root, "normalizer", data.copy(Doc::parse(normalizer).root()));
        data.obj_put(root.at("model").at("vocab"), "<|control|>", data.i64(155000));
        auto& owner = config_entry ? cfg : data;
        auto token  = owner.obj();
        owner.obj_put(token, "content", owner.str(content));
        for (const auto key : {"lstrip", "rstrip", "single_word"})
            owner.obj_put(token, key, owner.boolean(false));
        owner.obj_put(token, "normalized", owner.boolean(true));
        owner.obj_put(token, "special", owner.boolean(true));
        if (config_entry) {
            cfg.obj_put(cfg.root().at("added_tokens_decoder"), std::to_string(id), token);
        } else {
            data.obj_put(token, "id", data.i64(id));
            data.arr_push(root.at("added_tokens"), token);
            if (duplicate) data.arr_push(root.at("added_tokens"), data.copy(token));
        }
        return Tokenizer({data.dump(), cfg.dump()});
    };
    for (bool decoder : {false, true}) {
        for (auto identity : {"null", R"({"type":"Sequence","normalizers":[]})"}) {
            const auto tok = load(decoder, identity, 155000, "<|control|>");
            CHECK(tok.encode("<|control|>") == std::vector<int>{155000});
            CHECK(tok.is_special_token(155000));
            CHECK(tok.decode_token_bytes(155000) == "<|control|>");
            CHECK(tok.encode("<|control|>", {.parse_added_tokens = false}).size() > 1);
            CHECK_THROWS_AS(load(decoder, identity, 155000, "different"), std::invalid_argument);
            CHECK_THROWS_AS(load(decoder, identity, 155001, "<|control|>"), std::invalid_argument);
        }
        CHECK_THROWS_AS(load(decoder, R"({"type":"NFC"})", 155000, "<|control|>"),
                        std::invalid_argument);
    }
    CHECK_THROWS_AS(load(false, "null", 155000, "<|control|>", true), std::invalid_argument);
}
