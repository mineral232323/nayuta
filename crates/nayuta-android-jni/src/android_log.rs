//! Android 実機向け `tracing` → `logcat` 転送（外部クレート非依存）。
//!
//! `tracing` の `WARN` / `ERROR` / `INFO` を NDK の `liblog.so`
//! （`__android_log_write`）へ流し、ONNX Runtime やアセットロードの診断メッセージを
//! `adb logcat -s NayutaRust` で観測できるようにする。

use std::ffi::{c_char, c_int, CString};
use std::fmt;
use std::sync::Once;

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

const TAG: &[u8] = b"NayutaRust\0";

// Android NDK `android/log.h` の `android_LogPriority`。
const LOG_INFO: c_int = 4;
const LOG_WARN: c_int = 5;
const LOG_ERROR: c_int = 6;
const LOG_DEBUG: c_int = 3;

#[link(name = "log")]
extern "C" {
    fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
}

static INIT: Once = Once::new();

/// `tracing` のグローバル購読者を一度だけ登録する（既に登録済みなら何もしない）。
pub fn init_once() {
    INIT.call_once(|| {
        let _ = tracing::subscriber::set_global_default(AndroidLogSubscriber);
    });
}

#[derive(Debug)]
struct AndroidLogSubscriber;

struct MessageVisitor {
    message: String,
    fields: String,
}

impl MessageVisitor {
    fn new() -> Self {
        Self {
            message: String::new(),
            fields: String::new(),
        }
    }

    fn finish(mut self) -> String {
        if self.message.is_empty() {
            return self.fields;
        }
        if !self.fields.is_empty() {
            self.message.push_str(" (");
            self.message.push_str(&self.fields);
            self.message.push(')');
        }
        self.message
    }
}

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        use fmt::Write;
        if field.name() == "message" {
            let _ = write!(self.message, "{value:?}");
        } else {
            if !self.fields.is_empty() {
                self.fields.push_str(", ");
            }
            let _ = write!(self.fields, "{}={value:?}", field.name());
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.push_str(value);
        } else {
            if !self.fields.is_empty() {
                self.fields.push_str(", ");
            }
            self.fields.push_str(field.name());
            self.fields.push('=');
            self.fields.push_str(value);
        }
    }
}

impl Subscriber for AndroidLogSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        *metadata.level() <= Level::INFO
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut visitor = MessageVisitor::new();
        event.record(&mut visitor);
        let text = visitor.finish();
        if text.is_empty() {
            return;
        }
        let prio = match *event.metadata().level() {
            Level::ERROR => LOG_ERROR,
            Level::WARN => LOG_WARN,
            Level::INFO => LOG_INFO,
            Level::DEBUG | Level::TRACE => LOG_DEBUG,
        };
        let sanitized = text.replace('\0', " ");
        if let Ok(c_msg) = CString::new(sanitized) {
            unsafe {
                __android_log_write(prio, TAG.as_ptr().cast::<c_char>(), c_msg.as_ptr());
            }
        }
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}
