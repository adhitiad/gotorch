package registry

import "testing"

func TestResolveManifest(t *testing.T) {
	m := validModelManifest()
	caps := RuntimeCapabilities{RuntimeVersion: "1.2.0", Architectures: []string{"llama"}, TokenizerTypes: []string{"bpe"}, DTypes: []string{"fp16"}, QuantizationMethods: []string{"q4_0"}, Operators: []string{"matmul"}, Features: []string{"cpu"}, MaxContextTokens: 8192}
	res, err := ResolveManifest(&m, caps)
	if err != nil || res.Status != ResolutionCompatible {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	bound, err := BindResolvedManifest(&m, caps)
	if err != nil || bound.Revision != m.Revision || bound.ManifestHash == "" {
		t.Fatalf("bound=%+v err=%v", bound, err)
	}

	bad := m.Clone()
	bad.Runtime.RequiredOps = []string{"conv3d"}
	res, _ = ResolveManifest(&bad, caps)
	if res.Status != ResolutionUnsupported {
		t.Fatalf("expected unsupported, got %+v", res)
	}

	norev := m.Clone()
	norev.Revision = ""
	res, _ = ResolveManifest(&norev, caps)
	if res.Status != ResolutionPolicyRejected {
		t.Fatalf("expected policy rejected, got %+v", res)
	}
}
