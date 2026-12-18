//! `config.toml` の原子的な読み書き。

use std::io;
use std::path::Path;

use nayuta_proto::NayutaConfig;

const CONFIG_HEADER: &str = "# Nayuta desktop IME configuration\n\
# Edited automatically by nayuta-settings / nayuta-cli, or edit by hand.\n\n";

/// `config.toml` を読み込む。ファイルが無ければ [`NayutaConfig::default()`] を返す。
///
/// 壊れたファイルは警告を出して既定値へフォールバックする（デーモンが設定不備で起動不能に
/// なると、ユーザーは設定画面を開くことすらできないため）。
pub fn load_config_file(path: &Path) -> NayutaConfig {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return NayutaConfig::default(),
        Err(err) => {
            tracing::warn!(path = %path.display(), error = %err, "failed to read config.toml; using defaults");
            return NayutaConfig::default();
        }
    };
    match toml::from_str::<NayutaConfig>(&text) {
        Ok(cfg) => cfg.sanitized(),
        Err(err) => {
            tracing::warn!(path = %path.display(), error = %err, "invalid config.toml; using defaults");
            // 破損・構文エラーのファイルをそのまま上書きして失わないようバックアップを残す。
            let backup_name = format!(
                "{}.bak",
                path.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("config.toml")
            );
            let backup_path = path.with_file_name(backup_name);
            let _ = std::fs::write(&backup_path, &text);
            NayutaConfig::default()
        }
    }
}

/// `config` を TOML として `path` へ原子的に書き出す（親ディレクトリは自動作成）。
pub fn save_config_file(path: &Path, config: &NayutaConfig) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let body = toml::to_string_pretty(config)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    let content = format!("{CONFIG_HEADER}{body}");

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("config.toml");
    let tmp_name = format!(".{file_name}.tmp.{}", std::process::id());
    let tmp_path = path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, content)?;
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_config_backs_up_original_before_returning_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let broken = "live_conversion = [broken\n";
        std::fs::write(&path, broken).unwrap();

        let cfg = load_config_file(&path);
        assert_eq!(cfg, NayutaConfig::default());
        let backup = std::fs::read_to_string(dir.path().join("config.toml.bak")).unwrap();
        assert_eq!(backup, broken);
    }
}
