//! Exact Python `\N{...}` Unicode character name lookup (Unicode 16.0 + `NameAliases.txt`).
//!
//! Python performs exact case-insensitive matching against `UnicodeData.txt` canonical names
//! and `NameAliases.txt` aliases (NOT UAX #44 loose matching). Because `unicode_names2::character`
//! uses loose matching by default, we verify canonical equality on lookup results and supplement
//! with a sorted binary-search table of official Unicode `NameAliases.txt` entries.

/// Looks up a Unicode character by exact case-insensitive Python `\N{name}` name.
pub fn lookup_unicode_name(name: &str) -> Option<char> {
    if name.is_empty() || !name.is_ascii() {
        return None;
    }
    let upper = name.to_ascii_uppercase();

    // 1. Check official Unicode NameAliases.txt table first (control chars, abbreviations, corrections).
    if let Ok(idx) = NAME_ALIASES.binary_search_by_key(&upper.as_str(), |&(alias, _)| alias) {
        return Some(NAME_ALIASES[idx].1);
    }

    // 2. Check unicode_names2 (Unicode 16.0) and enforce exact canonical match (rejecting loose matches).
    let ch = unicode_names2::character(&upper)?;
    let canonical = unicode_names2::name(ch)?;
    let mut matches = true;
    let mut canonical_len = 0usize;
    let upper_bytes = upper.as_bytes();
    for piece in canonical {
        let pb = piece.as_bytes();
        if upper_bytes.get(canonical_len..canonical_len + pb.len()) != Some(pb) {
            matches = false;
            break;
        }
        canonical_len += pb.len();
    }
    if matches && canonical_len == upper_bytes.len() {
        Some(ch)
    } else {
        None
    }
}

/// Sorted table of official Unicode `NameAliases.txt` entries (control, abbreviation, correction, alternate).
static NAME_ALIASES: &[(&str, char)] = &[
    ("ACK", '\u{0006}'),
    ("ACKNOWLEDGE", '\u{0006}'),
    ("ALERT", '\u{0007}'),
    ("APC", '\u{009F}'),
    ("APPLICATION PROGRAM COMMAND", '\u{009F}'),
    ("BACKSPACE", '\u{0008}'),
    ("BEL", '\u{0007}'),
    ("BELL", '\u{0007}'),
    ("BOM", '\u{FEFF}'),
    ("BPH", '\u{0082}'),
    ("BREAK PERMITTED HERE", '\u{0082}'),
    ("BS", '\u{0008}'),
    ("BYTE ORDER MARK", '\u{FEFF}'),
    (
        "BYZANTINE MUSICAL SYMBOL FHTORA SKLIRON CHROMA VASIS",
        '\u{1D0C5}',
    ),
    ("CAN", '\u{0018}'),
    ("CANCEL", '\u{0018}'),
    ("CANCEL CHARACTER", '\u{0094}'),
    ("CARRIAGE RETURN", '\u{000D}'),
    ("CCH", '\u{0094}'),
    ("CGJ", '\u{034F}'),
    ("CHARACTER TABULATION", '\u{0009}'),
    ("CHARACTER TABULATION SET", '\u{0088}'),
    ("CHARACTER TABULATION WITH JUSTIFICATION", '\u{0089}'),
    ("CONTROL SEQUENCE INTRODUCER", '\u{009B}'),
    ("CR", '\u{000D}'),
    ("CSI", '\u{009B}'),
    ("DATA LINK ESCAPE", '\u{0010}'),
    ("DC1", '\u{0011}'),
    ("DC2", '\u{0012}'),
    ("DC3", '\u{0013}'),
    ("DC4", '\u{0014}'),
    ("DCS", '\u{0090}'),
    ("DEL", '\u{007F}'),
    ("DELETE", '\u{007F}'),
    ("DEVICE CONTROL FOUR", '\u{0014}'),
    ("DEVICE CONTROL ONE", '\u{0011}'),
    ("DEVICE CONTROL STRING", '\u{0090}'),
    ("DEVICE CONTROL THREE", '\u{0013}'),
    ("DEVICE CONTROL TWO", '\u{0012}'),
    ("DLE", '\u{0010}'),
    ("EM", '\u{0019}'),
    ("END OF GUARDED AREA", '\u{0097}'),
    ("END OF MEDIUM", '\u{0019}'),
    ("END OF PROTECTED AREA", '\u{0097}'),
    ("END OF SELECTED AREA", '\u{0087}'),
    ("END OF TEXT", '\u{0003}'),
    ("END OF TRANSMISSION", '\u{0004}'),
    ("END OF TRANSMISSION BLOCK", '\u{0017}'),
    ("ENQ", '\u{0005}'),
    ("ENQUIRY", '\u{0005}'),
    ("EOT", '\u{0004}'),
    ("EPA", '\u{0097}'),
    ("ESA", '\u{0087}'),
    ("ESC", '\u{001B}'),
    ("ESCAPE", '\u{001B}'),
    ("ETB", '\u{0017}'),
    ("ETX", '\u{0003}'),
    ("FF", '\u{000C}'),
    ("FILE SEPARATOR", '\u{001C}'),
    ("FORM FEED", '\u{000C}'),
    ("FS", '\u{001C}'),
    ("GROUP SEPARATOR", '\u{001D}'),
    ("GS", '\u{001D}'),
    ("HORIZONTAL TABULATION", '\u{0009}'),
    ("HORIZONTAL TABULATION SET", '\u{0088}'),
    ("HORIZONTAL TABULATION WITH JUSTIFICATION", '\u{0089}'),
    ("HT", '\u{0009}'),
    ("HTJ", '\u{0089}'),
    ("HTS", '\u{0088}'),
    ("IND", '\u{0084}'),
    ("INDEX", '\u{0084}'),
    ("INFORMATION SEPARATOR FOUR", '\u{001C}'),
    ("INFORMATION SEPARATOR ONE", '\u{001F}'),
    ("INFORMATION SEPARATOR THREE", '\u{001D}'),
    ("INFORMATION SEPARATOR TWO", '\u{001E}'),
    ("IS1", '\u{001F}'),
    ("IS2", '\u{001E}'),
    ("IS3", '\u{001D}'),
    ("IS4", '\u{001C}'),
    ("LATIN CAPITAL LETTER GHA", '\u{01A2}'),
    ("LATIN SMALL LETTER GHA", '\u{01A3}'),
    ("LF", '\u{000A}'),
    ("LINE FEED", '\u{000A}'),
    ("LINE TABULATION", '\u{000B}'),
    ("LINE TABULATION SET", '\u{008A}'),
    ("LOCKING-SHIFT ONE", '\u{000E}'),
    ("LOCKING-SHIFT ZERO", '\u{000F}'),
    ("LRE", '\u{202A}'),
    ("LRI", '\u{2066}'),
    ("LRM", '\u{200E}'),
    ("LRO", '\u{202D}'),
    ("MESSAGE WAITING", '\u{0095}'),
    ("MW", '\u{0095}'),
    ("NAK", '\u{0015}'),
    ("NBH", '\u{0083}'),
    ("NBSP", '\u{00A0}'),
    ("NEGATIVE ACKNOWLEDGE", '\u{0015}'),
    ("NEL", '\u{0085}'),
    ("NEW LINE", '\u{000A}'),
    ("NEXT LINE", '\u{0085}'),
    ("NL", '\u{000A}'),
    ("NNBSP", '\u{202F}'),
    ("NO BREAK HERE", '\u{0083}'),
    ("NUL", '\u{0000}'),
    ("NULL", '\u{0000}'),
    ("OPERATING SYSTEM COMMAND", '\u{009D}'),
    ("OSC", '\u{009D}'),
    ("PAD", '\u{0080}'),
    ("PADDING CHARACTER", '\u{0080}'),
    ("PARTIAL LINE BACKWARD", '\u{008C}'),
    ("PARTIAL LINE DOWN", '\u{008B}'),
    ("PARTIAL LINE FORWARD", '\u{008B}'),
    ("PARTIAL LINE UP", '\u{008C}'),
    ("PDF", '\u{202C}'),
    ("PDI", '\u{2069}'),
    ("PLD", '\u{008B}'),
    ("PLU", '\u{008C}'),
    ("PM", '\u{009E}'),
    (
        "PRESENTATION FORM FOR VERTICAL RIGHT WHITE LENTICULAR BRAKCET",
        '\u{FE18}',
    ),
    ("PRIVACY MESSAGE", '\u{009E}'),
    ("PRIVATE USE ONE", '\u{0091}'),
    ("PRIVATE USE TWO", '\u{0092}'),
    ("PU1", '\u{0091}'),
    ("PU2", '\u{0092}'),
    ("RECORD SEPARATOR", '\u{001E}'),
    ("REVERSE INDEX", '\u{008D}'),
    ("REVERSE LINE FEED", '\u{008D}'),
    ("RI", '\u{008D}'),
    ("RLE", '\u{202B}'),
    ("RLI", '\u{2067}'),
    ("RLM", '\u{200F}'),
    ("RLO", '\u{202E}'),
    ("RS", '\u{001E}'),
    ("SCI", '\u{009A}'),
    ("SET TRANSMIT STATE", '\u{0093}'),
    ("SGC", '\u{0099}'),
    ("SHIFT IN", '\u{000F}'),
    ("SHIFT OUT", '\u{000E}'),
    ("SHY", '\u{00AD}'),
    ("SI", '\u{000F}'),
    ("SINGLE CHARACTER INTRODUCER", '\u{009A}'),
    ("SINGLE GRAPHIC CHARACTER INTRODUCER", '\u{0099}'),
    ("SINGLE SHIFT THREE", '\u{008F}'),
    ("SINGLE SHIFT TWO", '\u{008E}'),
    ("SO", '\u{000E}'),
    ("SOH", '\u{0001}'),
    ("SOS", '\u{0098}'),
    ("SP", '\u{0020}'),
    ("SPA", '\u{0096}'),
    ("SS2", '\u{008E}'),
    ("SS3", '\u{008F}'),
    ("SSA", '\u{0086}'),
    ("ST", '\u{009C}'),
    ("START OF GUARDED AREA", '\u{0096}'),
    ("START OF HEADING", '\u{0001}'),
    ("START OF PROTECTED AREA", '\u{0096}'),
    ("START OF SELECTED AREA", '\u{0086}'),
    ("START OF STRING", '\u{0098}'),
    ("START OF TEXT", '\u{0002}'),
    ("STRING TERMINATOR", '\u{009C}'),
    ("STS", '\u{0093}'),
    ("STX", '\u{0002}'),
    ("SUB", '\u{001A}'),
    ("SUBSTITUTE", '\u{001A}'),
    ("SYN", '\u{0016}'),
    ("SYNCHRONOUS IDLE", '\u{0016}'),
    ("TAB", '\u{0009}'),
    ("UNIT SEPARATOR", '\u{001F}'),
    ("US", '\u{001F}'),
    ("VERTICAL TABULATION", '\u{000B}'),
    ("VS1", '\u{FE00}'),
    ("VS16", '\u{FE0F}'),
    ("VT", '\u{000B}'),
    ("VTS", '\u{008A}'),
    ("WEIERSTRASS ELLIPTIC FUNCTION", '\u{2118}'),
    ("WJ", '\u{2060}'),
    ("ZWJ", '\u{200D}'),
    ("ZWNBSP", '\u{FEFF}'),
    ("ZWNJ", '\u{200C}'),
    ("ZWSP", '\u{200B}'),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_table_is_strictly_sorted() {
        for pair in NAME_ALIASES.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "NAME_ALIASES out of order: {:?} >= {:?}",
                pair[0].0,
                pair[1].0
            );
        }
    }

    #[test]
    fn exact_matching_and_aliases() {
        assert_eq!(lookup_unicode_name("BEL"), Some('\u{0007}'));
        assert_eq!(lookup_unicode_name("zwsp"), Some('\u{200B}'));
        assert_eq!(
            lookup_unicode_name("LATIN CAPITAL LETTER GHA"),
            Some('\u{01A2}')
        );
        assert_eq!(lookup_unicode_name("SNOWMAN"), Some('\u{2603}'));
        assert_eq!(lookup_unicode_name("LOW LINE"), Some('_'));
        // Loose matches rejected!
        assert_eq!(lookup_unicode_name("Low_Line"), None);
        assert_eq!(lookup_unicode_name("lowline"), None);
    }
}
