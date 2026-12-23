//! 品詞付きユーザー辞書（`user_dict.tsv`）。
//!
//! 保存形式は `読み\t表記[\t品詞ID]\n`。 既定の [`UserPos::Noun`] は 3 列目を省略するため、
//! 既存の 2 列 TSV（Desktop 旧版）と Android の品詞付きエクスポートの **両方** をそのまま
//! 読める（`docs/rust-unification.md` §5.2）。 候補の先頭固定は
//! [`crate::NayutaEngine::set_user_dict_prefer_top`] で切り替える。

use std::collections::HashSet;
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};

use indexmap::IndexMap;
use nayuta_proto::{UserDictEntry, UserPos};

use crate::error::{EngineError, Result};

/// 1 語分の保存内容（表記 + 品詞）。
#[derive(Debug, Clone, PartialEq, Eq)]
struct StoredEntry {
    surface: String,
    pos: UserPos,
}

/// 原子的な TSV 永続化を行う可変ユーザー辞書。
pub struct UserDictionary {
    path: PathBuf,
    entries: IndexMap<String, Vec<StoredEntry>>,
}

impl fmt::Debug for UserDictionary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UserDictionary")
            .field("path", &self.path)
            .field("entries", &self.len())
            .finish()
    }
}

impl UserDictionary {
    /// `path` の辞書を開く（無ければ空）。
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut dict = UserDictionary {
            path,
            entries: IndexMap::new(),
        };
        dict.reload()?;
        Ok(dict)
    }

    /// 空のインメモリ辞書（`path` へ永続化する）。
    pub fn empty(path: impl AsRef<Path>) -> Self {
        UserDictionary {
            path: path.as_ref().to_path_buf(),
            entries: IndexMap::new(),
        }
    }

    /// 永続化先。
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// TSV を読み直し、インメモリ状態を捨てる。
    pub fn reload(&mut self) -> Result<()> {
        self.entries.clear();
        let text = match std::fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(EngineError::io(&self.path, e)),
        };
        for line in text.split('\n') {
            let Some((reading, surface, pos)) = parse_line(line) else {
                continue;
            };
            self.push_loaded(&reading, &surface, pos);
        }
        Ok(())
    }

    /// `(reading, surface)` を先頭に追加する。重複は無視し、品詞だけ更新する。
    ///
    /// 戻り値は「辞書が変化したか」。
    pub fn add(&mut self, reading: &str, surface: &str) -> bool {
        self.add_with_pos(reading, surface, UserPos::default())
    }

    /// 品詞を指定して `(reading, surface)` を先頭に追加する。
    pub fn add_with_pos(&mut self, reading: &str, surface: &str, pos: UserPos) -> bool {
        if reading.is_empty() || surface.is_empty() {
            return false;
        }
        let list = self.entries.entry(reading.to_string()).or_default();
        if let Some(existing) = list.iter_mut().find(|e| e.surface == surface) {
            if existing.pos == pos {
                return false;
            }
            // 既登録の表記は品詞だけ更新する（候補順は変えない）。
            existing.pos = pos;
            return true;
        }
        list.insert(
            0,
            StoredEntry {
                surface: surface.to_string(),
                pos,
            },
        );
        true
    }

    /// `(reading, surface)` を先頭へ移動する（既存なら順序だけ変更）。
    pub fn promote(&mut self, reading: &str, surface: &str) -> bool {
        if reading.is_empty() || surface.is_empty() {
            return false;
        }
        let list = self.entries.entry(reading.to_string()).or_default();
        if list.first().is_some_and(|e| e.surface == surface) {
            return false;
        }
        let found = list
            .iter()
            .position(|e| e.surface == surface)
            .map(|index| list.remove(index));
        match found {
            Some(entry) => {
                list.insert(0, entry);
                true
            }
            None => {
                list.insert(
                    0,
                    StoredEntry {
                        surface: surface.to_string(),
                        pos: UserPos::default(),
                    },
                );
                true
            }
        }
    }

    /// 登録済みの語の品詞を変える。未登録なら `false`。
    pub fn set_pos(&mut self, reading: &str, surface: &str, pos: UserPos) -> bool {
        let Some(list) = self.entries.get_mut(reading) else {
            return false;
        };
        let Some(existing) = list.iter_mut().find(|e| e.surface == surface) else {
            return false;
        };
        if existing.pos == pos {
            return false;
        }
        existing.pos = pos;
        true
    }

    /// `(reading, surface)` を削除する。削除できたら `true`。
    pub fn remove(&mut self, reading: &str, surface: &str) -> bool {
        let Some(list) = self.entries.get_mut(reading) else {
            return false;
        };
        let before = list.len();
        list.retain(|e| e.surface != surface);
        let removed = list.len() != before;
        if list.is_empty() {
            self.entries.shift_remove(reading);
        }
        removed
    }

    /// `reading` に登録された表記（新しい順）。
    pub fn entries(&self, reading: &str) -> Vec<String> {
        self.entries
            .get(reading)
            .map(|list| list.iter().map(|e| e.surface.clone()).collect())
            .unwrap_or_default()
    }

    /// `(reading, surface)` の品詞（未登録なら `None`）。
    pub fn pos_of(&self, reading: &str, surface: &str) -> Option<UserPos> {
        self.entries
            .get(reading)?
            .iter()
            .find(|e| e.surface == surface)
            .map(|e| e.pos)
    }

    /// `reading` の登録内容（品詞込み、登録順）。
    pub fn entries_with_pos(&self, reading: &str) -> Vec<UserDictEntry> {
        self.entries
            .get(reading)
            .map(|list| {
                list.iter()
                    .map(|e| UserDictEntry::with_pos(reading, e.surface.clone(), e.pos))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// 品詞の優先順（固有名詞 → 人名 → 地名 → 名詞 → その他）に並べた登録内容。
    pub fn entries_by_pos(&self, reading: &str) -> Vec<UserDictEntry> {
        let mut out = self.entries_with_pos(reading);
        out.sort_by_key(|e| e.pos.priority());
        out
    }

    /// 読みから推測できない語（固有名詞・人名・地名）の表記。
    pub fn proper_entries(&self, reading: &str) -> Vec<String> {
        self.entries
            .get(reading)
            .map(|list| {
                list.iter()
                    .filter(|e| e.pos.is_proper())
                    .map(|e| e.surface.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// 固有名詞系以外の表記（文脈任せのときに候補の後ろへ回す）。
    pub fn contextual_entries(&self, reading: &str) -> Vec<String> {
        self.entries
            .get(reading)
            .map(|list| {
                list.iter()
                    .filter(|e| !e.pos.is_proper())
                    .map(|e| e.surface.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// 全登録内容を読み順で返す（エクスポート順）。
    pub fn all_entries_with_pos(&self) -> Vec<UserDictEntry> {
        let mut out: Vec<UserDictEntry> = Vec::with_capacity(self.len());
        for (reading, list) in &self.entries {
            for entry in list {
                out.push(UserDictEntry::with_pos(
                    reading,
                    entry.surface.clone(),
                    entry.pos,
                ));
            }
        }
        out.sort_by(|a, b| a.reading.cmp(&b.reading));
        out
    }

    /// 全 `(reading, surface)` を読み順で返す。
    pub fn all_entries(&self) -> Vec<(String, String)> {
        self.all_entries_with_pos()
            .into_iter()
            .map(|e| (e.reading, e.surface))
            .collect()
    }

    /// `flag` ごとに 1 回だけ条件に合うエントリを消す。
    ///
    /// Android の `UserDictionary.pruneOnceIf` と同じで、後からユーザーが登録し直した語は
    /// 残る（適用済みフラグを辞書の隣に保存する）。
    pub fn prune_once<F>(&mut self, flag: &str, mut should_remove: F) -> Result<usize>
    where
        F: FnMut(&str, &str) -> bool,
    {
        let flags_path = self.flags_path();
        let applied = std::fs::read_to_string(&flags_path).unwrap_or_default();
        if applied.lines().any(|line| line.trim() == flag) {
            return Ok(0);
        }
        let mut removed = 0usize;
        self.entries.retain(|reading, list| {
            list.retain(|entry| {
                if should_remove(reading, &entry.surface) {
                    removed += 1;
                    false
                } else {
                    true
                }
            });
            !list.is_empty()
        });
        if removed > 0 {
            self.save()?;
        }
        let mut flags = applied;
        if !flags.is_empty() && !flags.ends_with('\n') {
            flags.push('\n');
        }
        flags.push_str(flag);
        flags.push('\n');
        if let Some(parent) = flags_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| EngineError::io(parent, e))?;
            }
        }
        std::fs::write(&flags_path, flags).map_err(|e| EngineError::io(&flags_path, e))?;
        Ok(removed)
    }

    /// 1 回限りの整理が適用済みかを記録するサイドカーファイル。
    fn flags_path(&self) -> PathBuf {
        let mut name = self.path.clone().into_os_string();
        name.push(".flags");
        PathBuf::from(name)
    }

    /// `(reading, surface)` の総数。
    pub fn len(&self) -> usize {
        self.entries.values().map(Vec::len).sum()
    }

    /// 1 件も登録されていないか。
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `読み\t表記[\t品詞]` 行を取り込む。重複は追加せず品詞だけ更新する。
    ///
    /// エクスポート時の候補順（新しいものが先頭）を復元するため、行は下から処理する。
    ///
    /// 戻り値は新規追加件数。
    pub fn import_tsv(&mut self, text: &str) -> usize {
        let mut added = 0usize;
        let mut seen: HashSet<(String, String)> = HashSet::new();
        for line in text.lines().collect::<Vec<_>>().into_iter().rev() {
            let Some((reading, surface, pos)) = parse_line(line) else {
                continue;
            };
            if !seen.insert((reading.clone(), surface.clone())) {
                continue;
            }
            if self.add_with_pos(&reading, &surface, pos) {
                added += 1;
            }
        }
        added
    }

    /// 全件削除。
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// `読み\t表記[\t品詞]\n` の TSV（候補優先順を保持）。
    pub fn to_tsv(&self) -> String {
        self.serialize()
    }

    fn push_loaded(&mut self, reading: &str, surface: &str, pos: UserPos) {
        let list = self.entries.entry(reading.to_string()).or_default();
        if list.iter().any(|e| e.surface == surface) {
            return;
        }
        list.push(StoredEntry {
            surface: surface.to_string(),
            pos,
        });
    }

    fn serialize(&self) -> String {
        let mut out = String::with_capacity(self.len() * 24);
        for (reading, list) in &self.entries {
            for entry in list {
                out.push_str(reading);
                out.push('\t');
                out.push_str(&entry.surface);
                // 既定の品詞は列ごと省く（品詞を知らない旧版でも読めるように）。
                if entry.pos != UserPos::default() {
                    out.push('\t');
                    out.push_str(entry.pos.id());
                }
                out.push('\n');
            }
        }
        out
    }

    /// 原子的に永続化する（同ディレクトリの一時ファイル → rename）。
    pub fn save(&self) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| EngineError::io(parent, e))?;
            }
        }
        let payload = self.serialize();
        let directory = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let mut temp = tempfile::Builder::new()
            .prefix(".user_dict")
            .suffix(".tmp")
            .tempfile_in(&directory)
            .map_err(|e| EngineError::io(&directory, e))?;
        temp.write_all(payload.as_bytes())
            .map_err(|e| EngineError::io(temp.path(), e))?;
        temp.flush().map_err(|e| EngineError::io(temp.path(), e))?;
        temp.as_file()
            .sync_all()
            .map_err(|e| EngineError::io(temp.path(), e))?;
        temp.persist(&self.path)
            .map_err(|e| EngineError::io(&self.path, e.error))?;
        Ok(())
    }
}

/// `読み\t表記[\t品詞]` の 1 行を読む。品詞列が無い旧行は既定の品詞にする。
fn parse_line(line: &str) -> Option<(String, String, UserPos)> {
    let line = line.strip_suffix('\r').unwrap_or(line);
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let (reading, rest) = line.split_once('\t')?;
    if reading.is_empty() {
        return None;
    }
    let (surface, pos) = match rest.split_once('\t') {
        Some((surface, pos)) => (surface, UserPos::from_id(pos).unwrap_or_default()),
        None => (rest, UserPos::default()),
    };
    if surface.is_empty() {
        return None;
    }
    Some((reading.to_string(), surface.to_string(), pos))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    #[test]
    fn add_inserts_at_front_and_dedupes() {
        let dir = temp_dir();
        let mut dict = UserDictionary::empty(dir.path().join("user_dict.tsv"));
        assert!(dict.add("いーろんますく", "イーロンマスク"));
        assert!(dict.add("いーろんますく", "ヰーロン"));
        assert!(!dict.add("いーろんますく", "イーロンマスク"));
        assert_eq!(
            dict.entries("いーろんますく"),
            vec!["ヰーロン".to_string(), "イーロンマスク".to_string()]
        );
        assert!(!dict.add("", "x"));
        assert!(!dict.add("x", ""));
        assert_eq!(dict.len(), 2);
        assert!(!dict.is_empty());

        // promote は先頭へ移動するだけで重複させない。
        assert!(!dict.promote("いーろんますく", "ヰーロン"));
        assert!(dict.promote("いーろんますく", "イーロンマスク"));
        assert_eq!(
            dict.entries("いーろんますく"),
            vec!["イーロンマスク".to_string(), "ヰーロン".to_string()]
        );
        assert!(dict.to_tsv().contains("いーろんますく\tイーロンマスク\n"));
    }

    #[test]
    fn remove_and_clear() {
        let dir = temp_dir();
        let mut dict = UserDictionary::empty(dir.path().join("user_dict.tsv"));
        dict.add("きょう", "今日");
        dict.add("きょう", "京");
        assert!(dict.remove("きょう", "今日"));
        assert!(!dict.remove("きょう", "今日"));
        assert_eq!(dict.entries("きょう"), vec!["京".to_string()]);
        dict.clear();
        assert!(dict.is_empty());
        assert!(dict.entries("きょう").is_empty());
    }

    #[test]
    fn save_and_reload_round_trip() {
        let dir = temp_dir();
        let path = dir.path().join("nested/user_dict.tsv");
        let mut dict = UserDictionary::empty(&path);
        dict.add("きょう", "今日");
        dict.add("あんどろいど", "Android");
        dict.save().unwrap();
        assert!(path.exists());

        let mut loaded = UserDictionary::open(&path).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.entries("きょう"), vec!["今日".to_string()]);
        assert_eq!(loaded.entries("あんどろいど"), vec!["Android".to_string()]);
        loaded.add("きょう", "京");
        loaded.save().unwrap();
        let reloaded = UserDictionary::open(&path).unwrap();
        assert_eq!(
            reloaded.entries("きょう"),
            vec!["京".to_string(), "今日".to_string()]
        );
    }

    #[test]
    fn all_entries_sorted_by_reading() {
        let dir = temp_dir();
        let mut dict = UserDictionary::empty(dir.path().join("user_dict.tsv"));
        dict.add("ん", "ん");
        dict.add("あ", "亜");
        dict.add("あ", "唖");
        let all = dict.all_entries();
        assert_eq!(all[0].0, "あ");
        assert_eq!(all[0].1, "唖");
        assert_eq!(all[1].1, "亜");
        assert_eq!(all[2].0, "ん");
    }

    #[test]
    fn import_tsv_restores_candidate_order() {
        let dir = temp_dir();
        let mut dict = UserDictionary::empty(dir.path().join("user_dict.tsv"));
        // 新しいものが先頭、というエクスポート順。
        let tsv = "# exported\nきょう\t京\nきょう\t今日\nあんどろいど\tAndroid\n";
        let added = dict.import_tsv(tsv);
        assert_eq!(added, 3);
        assert_eq!(
            dict.entries("きょう"),
            vec!["京".to_string(), "今日".to_string()]
        );
        assert_eq!(dict.import_tsv(tsv), 0);
        assert_eq!(dict.len(), 3);
    }

    #[test]
    fn pos_aware_round_trip_and_backward_compatibility() {
        let dir = temp_dir();
        let path = dir.path().join("user_dict.tsv");
        let mut dict = UserDictionary::empty(&path);
        assert!(dict.add_with_pos("いーろんますく", "イーロンマスク", UserPos::Person));
        assert!(dict.add_with_pos("とうきょう", "東京", UserPos::Place));
        assert!(dict.add("とうきょう", "東鳩"));
        assert_eq!(dict.len(), 3);
        dict.save().unwrap();

        // 既定の品詞（名詞）は 3 列目を書かない → 旧版でも読める。
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("とうきょう\t東鳩\n"));
        assert!(text.contains("いーろんますく\tイーロンマスク\tperson\n"));

        let loaded = UserDictionary::open(&path).unwrap();
        assert_eq!(
            loaded.all_entries_with_pos(),
            vec![
                UserDictEntry::with_pos("いーろんますく", "イーロンマスク", UserPos::Person),
                UserDictEntry::with_pos("とうきょう", "東鳩", UserPos::Noun),
                UserDictEntry::with_pos("とうきょう", "東京", UserPos::Place),
            ]
        );
        assert_eq!(loaded.proper_entries("とうきょう"), vec!["東京".to_string()]);
        assert_eq!(
            loaded.contextual_entries("とうきょう"),
            vec!["東鳩".to_string()]
        );
        // 品詞の優先順（固有名詞系が先）に並ぶ。
        let by_pos = loaded.entries_by_pos("とうきょう");
        assert_eq!(by_pos[0].surface, "東京");
        assert_eq!(by_pos[1].surface, "東鳩");
    }

    #[test]
    fn set_pos_updates_existing_entry() {
        let mut dict = UserDictionary::empty("mem.tsv");
        dict.add("なごや", "名古屋");
        assert!(!dict.set_pos("なごや", "名古屋", UserPos::Noun));
        assert!(dict.set_pos("なごや", "名古屋", UserPos::Place));
        assert_eq!(dict.proper_entries("なごや"), vec!["名古屋".to_string()]);
        assert!(!dict.set_pos("なごや", "存在しない", UserPos::Place));
        // 3 列 TSV の取り込みでも品詞が反映される。
        let mut imported = UserDictionary::empty("mem.tsv");
        assert_eq!(imported.import_tsv("なごや\t名古屋\t地名\n"), 1);
        assert_eq!(
            imported.entries_with_pos("なごや"),
            vec![UserDictEntry::with_pos("なごや", "名古屋", UserPos::Place)]
        );
    }

    #[test]
    fn prune_once_removes_entries_only_the_first_time() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("user_dict.tsv");
        let mut dict = UserDictionary::open(&path).unwrap();
        dict.add("きょう", "京");
        dict.add("きょう", "強");
        dict.add("たろう", "太郎");
        dict.save().unwrap();

        let removed = dict
            .prune_once("homophones", |reading, surface| {
                reading == "きょう" && surface == "京"
            })
            .unwrap();
        assert_eq!(removed, 1);
        assert_eq!(
            dict.entries("きょう"),
            vec!["強".to_string()],
            "未知語は残る"
        );
        assert!(path.with_extension("tsv.flags").exists());

        // 登録し直した語を 2 回目の整理で消してはいけない。
        dict.add("きょう", "京");
        let removed = dict
            .prune_once("homophones", |reading, surface| {
                reading == "きょう" && surface == "京"
            })
            .unwrap();
        assert_eq!(removed, 0);
        assert_eq!(dict.entries("きょう").len(), 2);

        // 同じファイルを開き直してもフラグは残っている。
        let mut reopened = UserDictionary::open(&path).unwrap();
        let removed = reopened.prune_once("homophones", |_, _| true).unwrap();
        assert_eq!(removed, 0);
    }

    #[test]
    fn missing_file_is_empty_not_an_error() {
        let dir = temp_dir();
        let dict = UserDictionary::open(dir.path().join("nope.tsv")).unwrap();
        assert!(dict.is_empty());
    }
}
