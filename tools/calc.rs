#[derive(Clone, Copy, Debug, PartialEq)]
enum Token {
    Num(f64),
    Op(char),
    LParen,
    RParen,
}

fn tokenize(expr: &str) -> Result<Vec<Token>, String> {
    let bytes = expr.as_bytes();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if matches!(ch, '+' | '-' | '*' | '/' | '%') {
            tokens.push(Token::Op(ch));
            i += 1;
        } else if ch == '(' {
            tokens.push(Token::LParen);
            i += 1;
        } else if ch == ')' {
            tokens.push(Token::RParen);
            i += 1;
        } else if ch.is_ascii_digit() || ch == '.' {
            let start = i;
            while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            let num: f64 = expr[start..i]
                .parse()
                .map_err(|_| format!("invalid number '{}'", &expr[start..i]))?;
            tokens.push(Token::Num(num));
        } else {
            return Err(format!("unsupported character '{ch}'"));
        }
    }
    return Ok(tokens)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut val = self.parse_term()?;
        
        while let Some(&Token::Op(op)) = self.tokens.get(self.pos) {
            if op != '+' && op != '-' {
                break;
            }
            self.pos += 1;
            let rhs = self.parse_term()?;
            val = if op == '+' { val + rhs } else { val - rhs };
        }

        return Ok(val)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut val = self.parse_factor()?;

        while let Some(&Token::Op(op)) = self.tokens.get(self.pos) {
            if !matches!(op, '*' | '/' | '%') {
                break;
            }
            self.pos += 1;
            let rhs = self.parse_factor()?;
            if (op == '/' || op == '%') && rhs == 0.0 {
                return Err("division by zero".to_string());
            }
            val = match op {
                '*' => val * rhs,
                '/' => val / rhs,
                '%' => val % rhs,
                _ => unreachable!(),
            };
        }

        return Ok(val)
    }

    fn parse_factor(&mut self) -> Result<f64, String> {
        match self.tokens.get(self.pos).copied() {
            Some(Token::Op('-')) => {
                self.pos += 1;
                Ok(-self.parse_factor()?)
            }
            Some(Token::Op('+')) => {
                self.pos += 1;
                self.parse_factor()
            }
            Some(Token::LParen) => {
                self.pos += 1;
                let val = self.parse_expr()?;
                if self.tokens.get(self.pos) != Some(&Token::RParen) {
                    return Err("missing closing ')'".to_string());
                }
                self.pos += 1;
                Ok(val)
            }
            Some(Token::Num(n)) => {
                self.pos += 1;
                Ok(n)
            }
            _ => Err("unexpected token in expression".to_string()),
        }
    }
}

pub fn eval_math(expr: &str) -> Result<String, String> {
    let tokens = tokenize(expr)?;
    if tokens.is_empty() {
        return Err("empty expression".to_string());
    }

    let mut parser = Parser {
        tokens: &tokens,
        pos: 0,
    };

    let res = parser.parse_expr()?;

    if parser.pos != tokens.len() || !res.is_finite() {
        return Err("invalid expression".to_string());
    }
    if (res.fract()).abs() < 1e-9 {
        return Ok(format!("{}", res.round() as i64))
    } else {
        let formatted = format!("{res:.6}");
        return Ok(formatted.trim_end_matches('0').trim_end_matches('.').to_string())
    }
}