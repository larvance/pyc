//! Indentation-aware error recovery helpers.

use pyc_lexer::TokenKind;

use crate::parser::Parser;

impl Parser<'_> {
    /// Recovers from a syntax error inside a simple statement by advancing to the next statement
    /// boundary (`NEWLINE`, `;`, `DEDENT`, or `EOF`) while respecting inner bracket balance.
    pub(crate) fn recover_to_stmt_end(&mut self) {
        let mut depth = 0u32;
        loop {
            match self.current_kind() {
                TokenKind::Eof => break,
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => {
                    depth = depth.saturating_add(1);
                    self.bump();
                }
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    self.bump();
                }
                TokenKind::Newline | TokenKind::Semi | TokenKind::Dedent if depth == 0 => {
                    break;
                }
                _ => {
                    self.bump();
                }
            }
        }
    }

    /// Recovers inside a bracketed list (`(...)`, `[...]`, `{...}`) by skipping tokens until
    /// `,`, `closing`, or `EOF` at the same nesting depth.
    pub(crate) fn recover_in_delimited(&mut self, closing: TokenKind) {
        let mut depth = 0u32;
        loop {
            let kind = self.current_kind();
            if kind == TokenKind::Eof {
                break;
            }
            if depth == 0 && (kind == closing || kind == TokenKind::Comma) {
                break;
            }
            match kind {
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => {
                    depth = depth.saturating_add(1);
                }
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                }
                _ => {}
            }
            self.bump();
        }
    }

    /// Skips stray tokens until the end of a compound statement header (`:` or `NEWLINE` or `EOF`).
    pub(crate) fn recover_to_colon_or_newline(&mut self) {
        while !matches!(
            self.current_kind(),
            TokenKind::Colon | TokenKind::Newline | TokenKind::Dedent | TokenKind::Eof
        ) {
            self.bump();
        }
    }
}
