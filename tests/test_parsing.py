from rag.config import LLMSettings, PathsSettings, Settings


def test_docling_markdown_cache_and_invalidation(tmp_path, monkeypatch):
    from docling.datamodel.base_models import InputFormat

    from rag import parsing

    settings = Settings(
        llm=LLMSettings(base_url="http://unused/v1", model="test"),
        paths=PathsSettings(parsed=tmp_path / "parsed"),
    )
    settings.vision.enabled = False
    converter = parsing._converter(settings.parsing, settings.vision)
    assert converter.format_to_options[InputFormat.PDF].pipeline_options.do_ocr is True
    path = tmp_path / "paper.md"
    path.write_text("# Attention\n\nAttention uses scaled dot products.")
    convert = parsing._convert
    calls = []

    def counted(*args):
        calls.append(args[0])
        return convert(*args)

    monkeypatch.setattr(parsing, "_convert", counted)
    first = parsing.parse_file(path, settings)
    second = parsing.parse_file(path, settings)
    assert "scaled dot products" in second.export_to_markdown()
    assert first.export_to_markdown() == second.export_to_markdown()
    assert len(calls) == 1
    settings.parsing.ocr = False
    parsing.parse_file(path, settings)
    assert len(calls) == 2
    assert len(list(settings.paths.parsed.glob("*.json"))) == 2
