use super::*;
use sha2::{Digest, Sha256};

#[test]
fn canonical_numbers_match_python_goldens() {
    let goldens = [
        (
            "1e-7",
            "{\"n\":1e-07}",
            "ff7a1315299260617fe404199e54e6d976a0b03e47da54fccec073c2fa48ff5c",
        ),
        (
            "1e20",
            "{\"n\":1e+20}",
            "ec663afd6a17a8746b0225837f32e4c9247c72d3a18f5e8118bc8f82606d7002",
        ),
        (
            "1e21",
            "{\"n\":1e+21}",
            "f1ee2b60ee95a3170fdc07a577e5f3514ced26867443d69da265acadead81007",
        ),
        (
            "1E+07",
            "{\"n\":10000000.0}",
            "87772da2223211b45dd5aa00f20709d76051678a14720c62cf784e155429f9de",
        ),
        (
            "1E-07",
            "{\"n\":1e-07}",
            "ff7a1315299260617fe404199e54e6d976a0b03e47da54fccec073c2fa48ff5c",
        ),
        (
            "1.234e+20",
            "{\"n\":1.234e+20}",
            "c19b1bd0bb2b8da6dbe6273eb062ebd5e332d9457b1d5b427d86aa6da3b8420c",
        ),
        (
            "1e+16",
            "{\"n\":1e+16}",
            "3b2cb112e050812d03ee42b0c83897293d662709d335a4f1ce7e59d29de23ac1",
        ),
        (
            "0.0001",
            "{\"n\":0.0001}",
            "eb596b9a807e0fbf971473088cea777fe589a090d1b5b9cc930861de6b95e2aa",
        ),
        (
            "0.00001",
            "{\"n\":1e-05}",
            "a4aaff4cb2776bd827d3e6a14a54ccc534ca6b62e36579fc1c53b537c89752a4",
        ),
        (
            "1e-4",
            "{\"n\":0.0001}",
            "eb596b9a807e0fbf971473088cea777fe589a090d1b5b9cc930861de6b95e2aa",
        ),
        (
            "1e-5",
            "{\"n\":1e-05}",
            "a4aaff4cb2776bd827d3e6a14a54ccc534ca6b62e36579fc1c53b537c89752a4",
        ),
        (
            "1.0",
            "{\"n\":1.0}",
            "3b6b06ecd1c968c8e738e0f11c4bb361fca80a9a694de22fe66a05286afbd081",
        ),
        (
            "1000000000000000.0",
            "{\"n\":1000000000000000.0}",
            "a95e2cc3d8684a865f41e75c24c86d23a4ecb2510f71f07a0ecf84ac367282b9",
        ),
        (
            "10000000000000000.0",
            "{\"n\":1e+16}",
            "3b2cb112e050812d03ee42b0c83897293d662709d335a4f1ce7e59d29de23ac1",
        ),
        (
            "-0.0",
            "{\"n\":-0.0}",
            "a8a313cade05001e69f7ddb5db01e1e2d06fb8f6913ab492cc4506d4e65d465a",
        ),
        (
            "-0",
            "{\"n\":0}",
            "f3013f933b9fb80ab6d995e7ad9da36f683837ba1d81e950c943d40111eac2f0",
        ),
        (
            "0",
            "{\"n\":0}",
            "f3013f933b9fb80ab6d995e7ad9da36f683837ba1d81e950c943d40111eac2f0",
        ),
        (
            "-7",
            "{\"n\":-7}",
            "bb4b8ce0247b48700fcc91e6175e2fd5fd53855a00db3847856881805c2ecfe3",
        ),
        (
            "9007199254740993",
            "{\"n\":9007199254740993}",
            "4ac8309cc76123ef6c5325ef925fc873e9b5856ec4f844ef1462f9303960378a",
        ),
        (
            "123456789012345678901234567890",
            "{\"n\":123456789012345678901234567890}",
            "03b8f78ef5e8a305f4cda82942db0c6accec4046b40457ae19055ea5e4fff2ac",
        ),
        (
            "5e-324",
            "{\"n\":5e-324}",
            "cf4df7d2834198d284947133d3ec7a66f3d94e8d447cac6a0783324211b36d43",
        ),
        (
            "1.7976931348623157e308",
            "{\"n\":1.7976931348623157e+308}",
            "9599e0f9672bfa5d654b432fa5f9b7ee04f35c607b3a3ff01ce97b070f8f2648",
        ),
        (
            "1e-4000",
            "{\"n\":0.0}",
            "0d28d3cd77714ad63fcc1827274f09b04ecd51aaa513304f214e5aa9bb3c3219",
        ),
    ];
    for (literal, expected, digest) in goldens {
        let row: Value = serde_json::from_str(&format!("{{\"n\":{literal}}}")).unwrap();
        let actual = canonical_bytes(&row);
        assert_eq!(
            String::from_utf8(actual.clone()).unwrap(),
            expected,
            "{literal}"
        );
        assert_eq!(format!("{:x}", Sha256::digest(actual)), digest, "{literal}");
    }
}

#[test]
fn canonical_strings_and_key_order_match_python() {
    let row: Value = serde_json::from_str("{\"s\":\"héllo 世界\\n\\\"\\\\\",\"n\":3}").unwrap();
    let actual = canonical_bytes(&row);
    assert_eq!(
        String::from_utf8(actual.clone()).unwrap(),
        "{\"n\":3,\"s\":\"héllo 世界\\n\\\"\\\\\"}"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(actual)),
        "6f1be87ce0fb4ffee0885e6e05693ae57b1b9a539f38e16742408c820df972ea"
    );
}

#[test]
fn overflowed_float_is_explicitly_rejected_during_split() {
    for literal in ["1e400", "-1e400"] {
        let row: Value = serde_json::from_str(&format!("{{\"n\":{literal}}}")).unwrap();
        let error = split_documents(&[row], 0.25).unwrap_err().to_string();
        assert!(error.contains("non-finite"), "{error}");
    }
}
