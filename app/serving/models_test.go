package serving

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestServerModelsAndMetadata(t *testing.T) {
	srv, err := New(Config{}, ModelInfo{ModelID: "alpha", Version: "v1", Ready: true}, fakeInfer{})
	if err != nil {
		t.Fatal(err)
	}
	if err := srv.SetModels([]ModelInfo{
		{ModelID: "alpha", Version: "v1"},
		{ModelID: "beta", Version: "v2", Revision: "r2"},
	}); err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	var list modelListResponse
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		t.Fatal(err)
	}
	if len(list.Models) != 2 || list.Models[0].ModelID != "alpha" || list.Models[1].ModelID != "beta" {
		t.Fatalf("models = %+v", list.Models)
	}
	if !list.Models[0].Ready {
		t.Fatal("global readiness must be reflected in the list")
	}

	cases := []struct {
		path string
		want string
	}{
		{"/v1/model", "alpha"},
		{"/v1/model?model_id=beta", "beta"},
		{"/v1/models/beta", "beta"},
	}
	for _, tc := range cases {
		resp, err := http.Get(ts.URL + tc.path)
		if err != nil {
			t.Fatalf("%s: %v", tc.path, err)
		}
		var info ModelInfo
		if err := json.NewDecoder(resp.Body).Decode(&info); err != nil {
			resp.Body.Close()
			t.Fatalf("%s: %v", tc.path, err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK || info.ModelID != tc.want {
			t.Fatalf("%s: status=%d model=%q want=%q", tc.path, resp.StatusCode, info.ModelID, tc.want)
		}
	}
	resp, err = http.Get(ts.URL + "/v1/models/missing")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("missing model status = %d", resp.StatusCode)
	}
}

func TestServerSetModelsValidation(t *testing.T) {
	srv, err := New(Config{}, ModelInfo{ModelID: "alpha", Version: "v1"}, fakeInfer{})
	if err != nil {
		t.Fatal(err)
	}
	if err := srv.SetModels(nil); err == nil {
		t.Fatal("empty model list must be rejected")
	}
	if err := srv.SetModels([]ModelInfo{{ModelID: "alpha", Version: "v1"}, {ModelID: "alpha", Version: "v2"}}); err == nil {
		t.Fatal("duplicate model_id must be rejected")
	}
	if err := srv.SetModels([]ModelInfo{{ModelID: "beta"}}); err == nil {
		t.Fatal("missing version must be rejected")
	}
	if got := srv.Models(); len(got) != 1 || got[0].ModelID != "alpha" {
		t.Fatalf("failed SetModels must not mutate state: %+v", got)
	}
}
