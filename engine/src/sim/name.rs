//! The names a battle copies and compares all the time (the key of a buff, a damage type or tag, the kind of a skill):
//! nearly always literals of the program, now and then built at run time (one key per unit). A copy allocates nothing.
//! Reads and compares like a `String`.
use std::rc::Rc;

#[derive(Clone)]
pub enum Name { Lit(&'static str), Run(Rc<str>) }

impl Name {
    #[inline(always)] pub const fn lit(s: &'static str) -> Name { Name::Lit(s) }
    /// a name built at run time, or read from the data
    pub fn run(s: &str) -> Name { if s.is_empty() { Name::Lit("") } else { Name::Run(Rc::from(s)) } }
    #[inline(always)] pub fn as_str(&self) -> &str { match self { Name::Lit(s) => s, Name::Run(s) => s } }
}
impl Default for Name { #[inline] fn default() -> Name { Name::Lit("") } }
impl std::ops::Deref for Name { type Target = str; #[inline(always)] fn deref(&self) -> &str { self.as_str() } }
impl AsRef<str> for Name { fn as_ref(&self) -> &str { self.as_str() } }
impl std::borrow::Borrow<str> for Name { fn borrow(&self) -> &str { self.as_str() } }
impl std::hash::Hash for Name { fn hash<H: std::hash::Hasher>(&self, h: &mut H) { self.as_str().hash(h) } }
impl std::fmt::Display for Name { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.pad(self.as_str()) } }
impl std::fmt::Debug for Name { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { std::fmt::Debug::fmt(self.as_str(), f) } }
impl serde::Serialize for Name { fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> { s.serialize_str(self.as_str()) } }

impl PartialEq for Name {
    /// two names of the same origin are one pointer
    #[inline]
    fn eq(&self, o: &Name) -> bool { let (a, b) = (self.as_str(), o.as_str()); a.len() == b.len() && (a.as_ptr() == b.as_ptr() || a == b) }
}
impl Eq for Name {}
impl PartialEq<str> for Name { #[inline(always)] fn eq(&self, o: &str) -> bool { self.as_str() == o } }
impl PartialEq<&str> for Name { #[inline(always)] fn eq(&self, o: &&str) -> bool { self.as_str() == *o } }
impl PartialEq<String> for Name { #[inline] fn eq(&self, o: &String) -> bool { self.as_str() == o } }
impl PartialEq<Name> for str { #[inline(always)] fn eq(&self, o: &Name) -> bool { self == o.as_str() } }
impl PartialEq<Name> for &str { #[inline(always)] fn eq(&self, o: &Name) -> bool { *self == o.as_str() } }
impl PartialEq<Name> for String { #[inline] fn eq(&self, o: &Name) -> bool { self == o.as_str() } }

impl From<&'static str> for Name { #[inline(always)] fn from(s: &'static str) -> Name { Name::Lit(s) } }
impl From<String> for Name { fn from(s: String) -> Name { Name::run(&s) } }
impl From<&String> for Name { fn from(s: &String) -> Name { Name::run(s) } }
impl From<&Name> for Name { #[inline] fn from(s: &Name) -> Name { s.clone() } }
impl From<Name> for String { fn from(s: Name) -> String { s.as_str().to_string() } }
impl From<&Name> for String { fn from(s: &Name) -> String { s.as_str().to_string() } }
impl From<Name> for serde_json::Value { fn from(s: Name) -> serde_json::Value { serde_json::Value::String(s.as_str().to_string()) } }
impl From<&Name> for serde_json::Value { fn from(s: &Name) -> serde_json::Value { serde_json::Value::String(s.as_str().to_string()) } }
