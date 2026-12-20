//! Query-string parsing that preserves repeated parameters (ASP.NET-style
//! `languages=zh&languages=en`).

use axum::http::Uri;

#[derive(Debug, Clone, Default)]
pub struct QueryParams {
    pairs: Vec<(String, String)>,
}

impl QueryParams {
    pub fn from_uri(uri: &Uri) -> Self {
        let Some(query) = uri.query() else {
            return Self::default();
        };
        let pairs = form_urlencoded::parse(query.as_bytes())
            .map(|(k, v)| (k.into_owned(), v.into_owned()))
            .collect();
        Self { pairs }
    }

    pub fn from_raw(raw: Option<&str>) -> Self {
        let pairs = form_urlencoded::parse(raw.unwrap_or("").as_bytes())
            .map(|(k, v)| (k.into_owned(), v.into_owned()))
            .collect();
        Self { pairs }
    }

    /// First value for a parameter (case-insensitive name match, like ASP.NET binding).
    pub fn get(&self, name: &str) -> Option<&str> {
        self.pairs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// All values for a repeated parameter.
    pub fn get_all(&self, name: &str) -> Vec<&str> {
        self.pairs
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
            .collect()
    }

    pub fn get_trimmed(&self, name: &str) -> Option<String> {
        self.get(name).map(|v| v.trim().to_string())
    }

    pub fn parse_f32(&self, name: &str) -> Result<Option<f32>, String> {
        match self.get(name) {
            None => Ok(None),
            Some(v) if v.trim().is_empty() => Ok(None),
            Some(v) => v
                .trim()
                .parse::<f32>()
                .map(Some)
                .map_err(|_| format!("The value '{v}' is not valid for parameter '{name}'.")),
        }
    }

    pub fn parse_i32(&self, name: &str) -> Result<Option<i32>, String> {
        match self.get(name) {
            None => Ok(None),
            Some(v) if v.trim().is_empty() => Ok(None),
            Some(v) => v
                .trim()
                .parse::<i32>()
                .map(Some)
                .map_err(|_| format!("The value '{v}' is not valid for parameter '{name}'.")),
        }
    }

    pub fn parse_bool(&self, name: &str, default: bool) -> Result<bool, String> {
        match self.get(name) {
            None => Ok(default),
            Some(v) if v.trim().is_empty() => Ok(default),
            Some(v) => match v.trim().to_ascii_lowercase().as_str() {
                "true" => Ok(true),
                "false" => Ok(false),
                _ => Err(format!(
                    "The value '{v}' is not valid for parameter '{name}'."
                )),
            },
        }
    }

    /// Language list: accepts repeated keys and comma-separated values.
    pub fn parse_languages(&self) -> Option<Vec<String>> {
        let mut languages = Vec::new();
        for value in self.get_all("languages") {
            for part in value.split(',') {
                let part = part.trim();
                if !part.is_empty() {
                    languages.push(part.to_string());
                }
            }
        }
        if languages.is_empty() {
            None
        } else {
            Some(languages)
        }
    }
}
