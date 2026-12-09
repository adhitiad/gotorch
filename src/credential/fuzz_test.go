package credential_test

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/credential"
)

// FuzzAuthenticateSecret memastikan secret arbitrary tidak pernah
// membuat Authenticate panic, tidak pernah lolos selain secret
// yang diterbitkan, dan tidak pernah bocor ke teks error.
func FuzzAuthenticateSecret(f *testing.F) {
	f.Add("wrong-secret-value")
	f.Add("")
	f.Add("short")

	f.Fuzz(func(t *testing.T, presented string) {
		provider, err := credential.NewStaticProvider(credential.Config{})
		if err != nil {
			t.Fatalf("NewStaticProvider: %v", err)
		}
		issued, err := provider.Issue(context.Background(), credential.IssueRequest{
			TenantID: "tenant-a", SubjectID: "svc", Kind: credential.KindService,
			WorkerID: "w-1", TTL: time.Hour,
		})
		if err != nil {
			t.Fatalf("Issue: %v", err)
		}
		_, err = provider.Authenticate(context.Background(), presented)
		if err == nil {
			if presented != issued.Secret() {
				t.Fatalf("hanya secret yang diterbitkan boleh lolos, presented=%q", presented)
			}
			return
		}
		if len(presented) >= 16 && strings.Contains(err.Error(), presented) {
			t.Fatal("error autentikasi membocorkan secret yang disajikan")
		}
	})
}
