package interop

import (
	"bytes"
	"fmt"
	"sort"
	"strings"
)

// FixtureCorpusReadmePath adalah lokasi tabel provenance T43.1 yang
// dihasilkan dari record korpus. Berkas ini bukan sumber kebenaran;
// record di src/interop/fixture_corpus_records_*.go adalah sumbernya.
const FixtureCorpusReadmePath = "src/interop/testdata/corpus/README.md"

// RenderFixtureCorpusReadme menghasilkan README deterministik dari
// korpus tervalidasi. Generator dan test memakai fungsi yang sama agar
// tabel provenance tidak dapat menyimpang dari record.
func RenderFixtureCorpusReadme(corpus FixtureCorpus) string {
	var buf bytes.Buffer
	buf.WriteString("# Interop fixture corpus (TASK_43 T43.1)\n\n")
	buf.WriteString("Generated from `InteropFixtureCorpus()`; do not edit by hand.\n\n")
	buf.WriteString("The corpus pins license-reviewed artifacts used as evidence for the\n")
	buf.WriteString("TASK_43 compatibility matrix. A fixture existing here never raises a\n")
	buf.WriteString("support level by itself: `interop/` adapters must still pass the\n")
	buf.WriteString("expectation recorded below.\n\n")
	buf.WriteString("Regenerate bytes, digests and this table only when a fixture truly changes:\n\n")
	buf.WriteString("```sh\n")
	buf.WriteString(fixtureCorpusUpdateEnv + "=1 go test ./src/interop -run TestWriteInteropFixtureCorpus -count=1\n")
	buf.WriteString("```\n\n")
	buf.WriteString("Regular CI never sets that variable and never downloads artifacts. It only\n")
	buf.WriteString("reads committed bytes, verifies every SHA-256 and runs the registered\n")
	buf.WriteString("adapters against the recorded entry file.\n\n")

	committed, downloads := 0, 0
	var committedBytes, downloadBytes int64
	formats := map[ArtifactFormatID]int{}
	kinds := map[FixtureKind]int{}
	for _, record := range corpus.Fixtures {
		if record.Availability == FixtureDownload {
			downloads++
			downloadBytes += fixtureRecordBytes(record)
			continue
		}
		committed++
		committedBytes += fixtureRecordBytes(record)
		formats[record.Format]++
		kinds[record.Kind]++
	}
	fmt.Fprintf(&buf, "Committed to the repository: **%d fixtures, %d kinds, %d bytes**.\n", committed, len(kinds), committedBytes)
	fmt.Fprintf(&buf, "Download-only pins (never vendored): **%d artifacts, %d bytes**.\n\n", downloads, downloadBytes)

	buf.WriteString("## Committed fixtures\n\n")
	buf.WriteString("| ID | Format | Kind | Expectation | Producer | Version | License | Source revision | Entry | Bytes |\n")
	buf.WriteString("| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |\n")
	for _, record := range corpus.Fixtures {
		if record.Availability != FixtureCommitted {
			continue
		}
		fmt.Fprintf(&buf, "| `%s` | %s | %s | %s | %s | %s | %s | `%s` | `%s` | %d |\n",
			record.ID, record.Format, record.Kind, record.Expectation,
			fixtureTableCell(record.Producer), fixtureTableCell(record.ProducerVersion),
			record.License, record.SourceRevision, record.Entry, fixtureRecordBytes(record))
	}

	buf.WriteString("\n## Format coverage\n\n")
	buf.WriteString("| Format | Committed fixtures | Kinds |\n")
	buf.WriteString("| --- | ---: | --- |\n")
	formatNames := make([]string, 0, len(formats))
	for format := range formats {
		formatNames = append(formatNames, string(format))
	}
	sort.Strings(formatNames)
	for _, name := range formatNames {
		format := ArtifactFormatID(name)
		kindSet := map[FixtureKind]struct{}{}
		for _, record := range corpus.Fixtures {
			if record.Availability == FixtureCommitted && record.Format == format {
				kindSet[record.Kind] = struct{}{}
			}
		}
		names := make([]string, 0, len(kindSet))
		for kind := range kindSet {
			names = append(names, string(kind))
		}
		sort.Strings(names)
		fmt.Fprintf(&buf, "| %s | %d | %s |\n", format, formats[format], strings.Join(names, ", "))
	}

	buf.WriteString("\n## Download-only pins\n\n")
	buf.WriteString("These large artifacts stay outside the repository. They are evidence only\n")
	buf.WriteString("after an operator downloads them to `GOTORCH_T41_FIXTURE_DIR` and the\n")
	buf.WriteString("TASK_41 pinned-fixture test verifies the same SHA-256.\n\n")
	buf.WriteString("| ID | Producer | Version | License | Source revision | File | Bytes | SHA-256 | URL |\n")
	buf.WriteString("| --- | --- | --- | --- | --- | --- | ---: | --- | --- |\n")
	for _, record := range corpus.Fixtures {
		if record.Availability != FixtureDownload {
			continue
		}
		file := record.Files[0]
		fmt.Fprintf(&buf, "| `%s` | %s | %s | %s | `%s` | `%s` | %d | `%s` | %s |\n",
			record.ID, fixtureTableCell(record.Producer), fixtureTableCell(record.ProducerVersion),
			record.License, record.SourceRevision, file.Path, file.SizeBytes, file.SHA256, record.SourceURL)
	}
	buf.WriteString("\nLicenses are recorded per fixture. Generated fixtures are MIT (this\n")
	buf.WriteString("repository's license); converted and upstream artifacts carry the license\n")
	buf.WriteString("recorded by their conversion record or upstream model card.\n")
	return buf.String()
}

func fixtureRecordBytes(record FixtureRecord) int64 {
	var total int64
	for _, file := range record.Files {
		total += file.SizeBytes
	}
	return total
}

func fixtureTableCell(value string) string {
	return strings.ReplaceAll(value, "|", "\\|")
}
