package interop

import (
	"bytes"
	"fmt"
)

func writeFixtureRecordLiteral(buf *bytes.Buffer, record FixtureRecord) {
	buf.WriteString("\t{\n")
	fmt.Fprintf(buf, "\t\tID: %q,\n", record.ID)
	fmt.Fprintf(buf, "\t\tFormat: %s,\n", fixtureFormatLiteral(record.Format))
	fmt.Fprintf(buf, "\t\tKind: %s,\n", fixtureKindLiteral(record.Kind))
	fmt.Fprintf(buf, "\t\tAvailability: %s,\n", fixtureAvailabilityLiteral(record.Availability))
	fmt.Fprintf(buf, "\t\tExpectation: %s,\n", fixtureExpectationLiteral(record.Expectation))
	fmt.Fprintf(buf, "\t\tProducer: %q,\n", record.Producer)
	fmt.Fprintf(buf, "\t\tProducerVersion: %q,\n", record.ProducerVersion)
	fmt.Fprintf(buf, "\t\tLicense: %q,\n", record.License)
	fmt.Fprintf(buf, "\t\tSourceRevision: %q,\n", record.SourceRevision)
	if record.SourceURL != "" {
		fmt.Fprintf(buf, "\t\tSourceURL: %q,\n", record.SourceURL)
	}
	if record.Notes != "" {
		fmt.Fprintf(buf, "\t\tNotes: %q,\n", record.Notes)
	}
	fmt.Fprintf(buf, "\t\tEntry: %q,\n", record.Entry)
	buf.WriteString("\t\tFiles: []FixtureFile{\n")
	for _, file := range record.Files {
		fmt.Fprintf(buf, "\t\t\t{Path: %q, SizeBytes: %d, SHA256: %q},\n", file.Path, file.SizeBytes, file.SHA256)
	}
	buf.WriteString("\t\t},\n\t},\n")
}

func fixtureFormatLiteral(format ArtifactFormatID) string {
	switch format {
	case ArtifactFormatSafetensors:
		return "ArtifactFormatSafetensors"
	case ArtifactFormatGGUF:
		return "ArtifactFormatGGUF"
	case ArtifactFormatNative:
		return "ArtifactFormatNative"
	case ArtifactFormatONNX:
		return "ArtifactFormatONNX"
	case ArtifactFormatNPY:
		return "ArtifactFormatNPY"
	case ArtifactFormatNPZ:
		return "ArtifactFormatNPZ"
	case ArtifactFormatRawManifest:
		return "ArtifactFormatRawManifest"
	default:
		panic("unknown fixture format " + string(format))
	}
}

func fixtureKindLiteral(kind FixtureKind) string {
	switch kind {
	case FixtureKindValid:
		return "FixtureKindValid"
	case FixtureKindMalformed:
		return "FixtureKindMalformed"
	case FixtureKindAdversarial:
		return "FixtureKindAdversarial"
	case FixtureKindTruncated:
		return "FixtureKindTruncated"
	case FixtureKindOversized:
		return "FixtureKindOversized"
	case FixtureKindAmbiguous:
		return "FixtureKindAmbiguous"
	case FixtureKindUnsupported:
		return "FixtureKindUnsupported"
	default:
		panic("unknown fixture kind " + string(kind))
	}
}

func fixtureAvailabilityLiteral(availability FixtureAvailability) string {
	if availability == FixtureDownload {
		return "FixtureDownload"
	}
	return "FixtureCommitted"
}

func fixtureExpectationLiteral(expectation FixtureExpectation) string {
	switch expectation {
	case FixtureExpectedAccepted:
		return "FixtureExpectedAccepted"
	case FixtureExpectedRejectedInspect:
		return "FixtureExpectedRejectedInspect"
	case FixtureExpectedRejectedOpen:
		return "FixtureExpectedRejectedOpen"
	case FixtureExpectedNotRun:
		return "FixtureExpectedNotRun"
	default:
		panic("unknown fixture expectation " + string(expectation))
	}
}
