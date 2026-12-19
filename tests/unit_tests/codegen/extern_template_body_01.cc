// RUN: %cxx -emit-llvm %s -o - | %filecheck %s --check-prefix=CLIENT
// RUN: %cxx -DPROVIDER -emit-llvm %s -o - | %filecheck %s --check-prefix=PROVIDER

template <class T> struct Reader {
  int read(T& record);
  template <class U> int count(U& record) { return record.count; }
};

template <class T>
int Reader<T>::read(T& record) { return count(record); }

template <class T>
int count(T& record) { return record.count; }

// Only the translation unit defining the specializations sees the members.
struct Record;
struct Entry;
extern template struct Reader<Record>;
extern template int Reader<Entry>::read(Entry&);
extern template int count(Record&);

#ifdef PROVIDER
struct Record { int count; };
struct Entry { int count; };
template struct Reader<Record>;
template int Reader<Entry>::read(Entry&);
template int count(Record&);

// PROVIDER-DAG: define weak_odr i32 @_ZN6ReaderI6RecordE4readERS0_(
// PROVIDER-DAG: define weak_odr i32 @_ZN6ReaderI5EntryE4readERS0_(
// PROVIDER-DAG: define weak_odr i32 @_Z5countI6RecordEiRT_(
#else
int use(Record& record, Entry& entry) {
  Reader<Record> r;
  Reader<Entry> e;
  return r.read(record) + e.read(entry) + count(record);
}

// CLIENT-DAG: declare i32 @_ZN6ReaderI6RecordE4readERS0_(
// CLIENT-DAG: declare i32 @_ZN6ReaderI5EntryE4readERS0_(
// CLIENT-DAG: declare i32 @_Z5countI6RecordEiRT_(
#endif
