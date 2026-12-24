# cutting code with a grammar: functions and classes stay whole, with their comments and their titles
import re

import pytest

from helpers.cases import cases
from helpers.chunks import FUNCTIONS
from rag_fs.ingest.code_splitter import code_language, split_code, use_grammars


def code_pieces(text, language, words):
    use_grammars("data/grammars")
    return [(text[s:e], title) for s, e, title in split_code(text, language, words)]


CLASS_A = "class A:\n    def x(self):\n        return 1\n\n    def y(self):\n        return 2"
NAMESPACE = "namespace app {\nint f() { return 1; }\nint g() { return 2; }\n}"
JAVA = "package p;\nimport q.R;\npublic class Main {\n    void a() { x(); }\n    void b() { y(); }\n}"
# (text, language, words, [(text of the chunk, its title)])
CODE_CASES = {
    "empty code has no chunks": ("", "python", 400, []),
    "only spaces has no chunks": ("  \n\n", "python", 400, []),
    "small code is one chunk with the name": ("def f():\n    return 1", "python", 400, [("def f():\n    return 1", "f")]),
    "functions that fit share a chunk": (
        "def f():\n    a = 1\n    b = 2\n\ndef g():\n    c = 3", "python", 400,
        [("def f():\n    a = 1\n    b = 2\n\ndef g():\n    c = 3", "f, g")]),
    "a full chunk closes before the next function": (
        "def f():\n    a = 1\n    b = 2\n\ndef g():\n    c = 3", "python", 10,
        [("def f():\n    a = 1\n    b = 2", "f"), ("def g():\n    c = 3", "g")]),
    "a big class is opened into its methods": (
        CLASS_A, "python", 6,
        [("class A:\n    def x(self):\n        return 1", "A > x"), ("def y(self):\n        return 2", "A > y")]),
    "a big function is cut between statements and keeps its name": (
        "def f():\n    a = 1\n    b = 2\n    c = 3", "python", 7, [("def f():\n    a = 1", "f"), ("b = 2\n    c = 3", "f")]),
    "decorators belong to the function": ("@cache\ndef f():\n    return 1", "python", 400, [("@cache\ndef f():\n    return 1", "f")]),
    "a hash comment is not a heading": ("# load\nx = 1", "python", 400, [("# load\nx = 1", "")]),
    "c: the name is inside the declarator": ("int main(void) {\n    return 0;\n}", "c", 400, [("int main(void) {\n    return 0;\n}", "main")]),
    "c: a function that returns a pointer": (
        "static char *name(int x) {\n    return 0;\n}", "c", 400, [("static char *name(int x) {\n    return 0;\n}", "name")]),
    "c++: a method written outside its class": (
        "int Parser::read(int x) {\n    return x;\n}", "cpp", 400, [("int Parser::read(int x) {\n    return x;\n}", "Parser::read")]),
    "c++: a small namespace is one chunk": ("namespace app {\nint f() { return 1; }\n}", "cpp", 400,
                                           [("namespace app {\nint f() { return 1; }\n}", "app")]),
    "c++: a big namespace gives a path of names": (
        NAMESPACE, "cpp", 8,
        [("namespace app {", "app"), ("int f() { return 1; }", "app > f"), ("int g() { return 2; }\n}", "app > g")]),
    "java: a class": ("public class Main {\n    void a() { }\n}", "java", 400, [("public class Main {\n    void a() { }\n}", "Main")]),
    "java: a big class is cut at whole lines": (
        JAVA, "java", 6,
        [("package p;\nimport q.R;", ""), ("public class Main {", "Main"), ("void a() { x(); }", "Main > a"),
         ("void b() { y(); }\n}", "Main > b")]),
    "c#: a class": ("class Program {\n    static void Main() { }\n}", "csharp", 400,
                    [("class Program {\n    static void Main() { }\n}", "Program")]),
    "greek letters do not move the positions": (
        "def f():\n    return 'γειά'\n\ndef g():\n    return 'κόσμε'", "python", 4,
        [("def f():\n    return 'γειά'", "f"), ("def g():\n    return 'κόσμε'", "g")]),
    "a long comment is cut into whole lines": (
        "/* a b c\nd e f\ng h */\nint x;", "c", 4, [("/* a b c", ""), ("d e f", ""), ("g h */", ""), ("int x;", "")]),
    "a line is never cut": (
        "int f() { if (a) { x(); } else { y(); } }", "c", 3, [("int f() { if (a) { x(); } else { y(); } }", "f")]),
    "a string keeps the words between its escapes": (
        'x = "a b c\\n d e f"', "python", 3, [('x = "a b c\\n d e f"', "")]),
    "a function opened on a shared line keeps its name": (
        "int x; int g(void) {\n    a = 1;\n    b = 2;\n}", "c", 11,
        [("int x; int g(void) {\n    a = 1;\n    b = 2;", "g"), ("}", "g")]),
    "a chunk without a function takes the deepest path": (
        "x = 1\nclass A:\n    y = 2\n    z = 3\n    w = 4", "python", 8,
        [("x = 1\nclass A:\n    y = 2", "A"), ("z = 3\n    w = 4", "A")]),
}


# a long string over many lines keeps every word, also the ones between its escapes
def test_split_code_long_string_keeps_every_word():
    text = 'x = """a b\\n c d\ne f\\n g h\ni j\\t k l\nm n"""\ny = 2'
    assert " ".join(piece for piece, _ in code_pieces(text, "python", 3)).split() == text.split()


@cases("text, language, words, expected", CODE_CASES)
def test_split_code(text, language, words, expected):
    assert code_pieces(text, language, words) == expected


@pytest.mark.parametrize("text", ["x = 1", ""], ids=["code", "empty"])
def test_split_code_rejects_bad_settings(text):
    with pytest.raises(ValueError):
        code_pieces(text, "python", 0)


# (extension, language): the language comes from the extension, and .h is read as C++ (D112)
@pytest.mark.parametrize("ext, language", [(".py", "python"), (".PY", "python"), (".c", "c"), (".h", "cpp"), (".H", "cpp"),
                                           (".cpp", "cpp"), (".cxx", "cpp"), (".java", "java"), (".cs", "csharp"),
                                           (".alpha", None), ("", None)])
def test_code_language(ext, language):
    assert code_language(ext) == language


C_CODE = "\n".join(
    f"/* function {i} */\nstatic int f{i}(int x) {{\n" + "".join(f"    x = x * {j} + {i};\n" for j in range(i % 11 + 1)) + "    return x;\n}\n"
    for i in range(60))
JAVA_CODE = "package p;\n\npublic class Big {\n" + "".join(
    f"    public int m{i}(int x) {{\n" + "".join(f"        x += {j};\n" for j in range(i % 9 + 1)) + "        return x;\n    }\n\n"
    for i in range(50)) + "}\n"


# for every file and limit: every word once and in order, the chunks are in order, start and end at
# whole lines, keep the limit, and a function that fits in the limit is never cut in two
@pytest.mark.parametrize("words", [400, 80, 30])
@pytest.mark.parametrize("text, language, function, function_end", [
    (FUNCTIONS, "python", r"def f\d+", "\ndef "), (C_CODE, "c", r"static int f\d+", "\n}\n"),
    (JAVA_CODE, "java", r"public int m\d+", "\n    }\n")], ids=["python", "c", "java"])
def test_split_code_keeps_functions_whole(text, language, function, function_end, words):
    use_grammars("data/grammars")
    found = split_code(text, language, words)
    assert " ".join(text[s:e] for s, e, _ in found).split() == text.split()
    for i, (start, end, title) in enumerate(found):
        piece = text[start:end]
        assert piece == piece.strip() and piece and isinstance(title, str)
        assert start == 0 or text[:start].rstrip(" \t").endswith("\n")
        assert end == len(text.rstrip()) or text[end:].lstrip(" \t").startswith("\n")
        assert len(piece.split()) <= words or "\n" not in piece  # only a single long line can pass the limit
        if i > 0:
            assert found[i - 1][1] < start
    starts = [start for start, _, _ in found]
    for match in re.finditer(function, text):
        begin = match.start()
        close = text.find(function_end, begin)
        close = len(text) if close == -1 else close
        if len(text[begin:close].split()) < words:
            assert not any(begin < s < close for s in starts), match.group()


# L53: a comment on its own line stays with the code after it; (text, language, words, [(text, title)])
COMMENT_CASES = {
    "a comment goes with the function after it": (
        "int a(void) { return 1; }\n// about b\nint b(void) {\n  return 2;\n}", "c", 9,
        [("int a(void) { return 1; }", "a"), ("// about b\nint b(void) {\n  return 2;\n}", "b")]),
    "a run of comments stays together": (
        "int a(void) { return 1; }\n// one\n// two\nint b(void) { return 2; }", "c", 10,
        [("int a(void) { return 1; }", "a"), ("// one\n// two\nint b(void) { return 2; }", "b")]),
    "a comment at the end of a line belongs to that line": (
        "int x;\nint a(void) { return 1; } // about a\nint b(void) {\n  return 2;\n}", "c", 13,
        [("int x;\nint a(void) { return 1; } // about a", "a"), ("int b(void) {\n  return 2;\n}", "b")]),
    "python": (
        "def a():\n    return 1\n\n# about b\ndef b():\n    return 2", "python", 7,
        [("def a():\n    return 1", "a"), ("# about b\ndef b():\n    return 2", "b")]),
    "only comments are still cut at lines": (
        "// a b\n// c d\n// e f\n// g h", "c", 6, [("// a b\n// c d", ""), ("// e f\n// g h", "")]),
}


@cases("text, language, words, expected", COMMENT_CASES)
def test_split_code_keeps_comments_with_code(text, language, words, expected):
    assert code_pieces(text, language, words) == expected


# a big array of data is opened like a function, and its pieces take its name
@pytest.mark.parametrize("text, language", [
    ("static const unsigned char logo[] = {\n" + "".join(f"  {i}, {i}, {i}, {i},\n" for i in range(40)) + "};", "c"),
    ("const DATA = [\n" + "".join(f"  {i}, {i}, {i}, {i},\n" for i in range(40)) + "];", "javascript"),
], ids=["c array", "js const"])
def test_split_code_big_data_takes_its_name(text, language):
    found = split_code(text, language, 30)
    assert len(found) > 1 and {title for _, _, title in found} == {"logo" if language == "c" else "DATA"}


# ---------- the title of every piece ----------

# L52: names inside wrappers (#ifndef, #ifdef, extern "C", templates, export), each name once,
# and export macros are not taken for the name; (text, language, words, [titles])
TITLE_CASES = {
    "an include guard": (
        "#ifndef A_H\n#define A_H\nint f(void) { return 1; }\nint g(void) { return 2; }\n#endif", "c", 400, ["f, g"]),
    "#ifdef and #else": ("#ifdef X\nint f(void) { return 1; }\n#else\nint g(void) { return 2; }\n#endif", "c", 400, ["f, g"]),
    "extern C": ('extern "C" {\nint f(void) { return 1; }\n}', "cpp", 400, ["f"]),
    "a template": ("template<typename T> T biggest(T a, T b) { return a; }", "cpp", 400, ["biggest"]),
    "export in typescript": ("export function f() { return 1 }\nexport class A { m() { return 2 } }", "typescript", 400, ["f, A"]),
    "an arrow function in a const": ("const f = () => { return 1 }\nconst x = 2", "javascript", 400, ["f"]),
    "the same name once": ("void a() {}\nvoid a(int x) {}", "cpp", 400, ["a"]),
    "an export macro is not the name": (
        "class FL_EXPORT Fl_Browser : public Fl_Browser_ {\npublic:\n  int x() { return 1; }\n};", "cpp", 400, ["Fl_Browser"]),
    "an api macro in a struct": ("struct GTEST_API_ Info {\n  int x;\n};", "cpp", 400, ["Info"]),
    "a struct named in capitals is a name": ("struct POINT {\n  int x;\n};", "c", 400, ["POINT"]),
    "a python main block": ("def f():\n    return 1\n\nif __name__ == '__main__':\n    f()", "python", 400, ["f"]),
}


@cases("text, language, words, expected", TITLE_CASES)
def test_split_code_titles(text, language, words, expected):
    found = split_code(text, language, words)
    assert [title for _, _, title in found] == expected
    assert [text[s:e] for s, e, _ in found] == [text]  # the text itself never changes


# a big class inside an include guard is opened, and its methods keep the path of names
def test_split_code_big_class_inside_a_guard():
    text = ("#ifndef A_H\n#define A_H\nclass A {\npublic:\n  int x() {\n    return 1;\n  }\n"
            "  int y() {\n    return 2;\n  }\n};\n#endif")
    titles = [title for _, _, title in split_code(text, "cpp", 8)]
    assert "A > x" in titles and "A > y" in titles


# a macro in front of a big class: the class is still opened and nothing is lost
def test_split_code_macro_keeps_every_word():
    text = "class FL_EXPORT Big : public Base {\n" + "".join(f"  int m{i}() {{ return {i}; }}\n" for i in range(30)) + "};"
    found = split_code(text, "cpp", 40)
    assert len(found) > 1 and all(t.startswith("Big") for _, _, t in found)
    covered = [False] * len(text)
    for s, e, _ in found:
        covered[s:e] = [True] * (e - s)
    assert all(covered[m.start()] for m in re.finditer(r"\S+", text))
