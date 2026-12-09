GO ?= go
STRESS_ITERATIONS ?= 20000
VERSION ?= 0.2.7-rc.1
BASE_REF ?= v0.2.6
ARTIFACTS_DIR ?= release-artifacts

.PHONY: fmt test race vet check bench stress bench-baseline examples docs-check supply-chain-check release-verify release-artifacts release-artifacts-verify release-notes api-compat version-check
fmt:
	gofmt -w .

test:
	$(GO) test ./...

race:
	$(GO) test -race ./...

vet:
	$(GO) vet ./...

check: test vet

bench:
	$(GO) test -bench=. -benchmem ./...

stress:
	GOTORCH_STRESS_ITERATIONS=$(STRESS_ITERATIONS) $(GO) test -tags=stress -count=1 ./src/distributed ./src/memory ./src/scheduler

bench-baseline:
	pwsh -NoProfile -File .github/scripts/collect-benchmarks.ps1

examples:
	$(GO) run ./cmd/examples inference
	$(GO) run ./cmd/examples training
	$(GO) run ./cmd/examples distributed

docs-check:
	pwsh -NoProfile -File .github/scripts/validate-docs.ps1

api-compat:
	pwsh -NoProfile -File .github/scripts/check-api-compat.ps1 -BaseRef $(BASE_REF)

version-check:
	pwsh -NoProfile -File .github/scripts/check-version-consistency.ps1

supply-chain-check:
	pwsh -NoProfile -File .github/scripts/verify-supply-chain.ps1 -AllowDirty

release-verify:
	pwsh -NoProfile -File .github/scripts/verify-release.ps1 -AllowDirty

release-artifacts:
	pwsh -NoProfile -File .github/scripts/build-release-artifacts.ps1 -OutputDir release-artifacts -Version $(VERSION) -AllowDirty

release-artifacts-verify:
	pwsh -NoProfile -File .github/scripts/verify-release-artifacts.ps1 -ArtifactsDir $(ARTIFACTS_DIR)

release-notes:
	pwsh -NoProfile -File .github/scripts/generate-changelog.ps1 -Version $(VERSION) -OutputPath RELEASE_NOTES.md

run:
	$(GO) run ./cmd/gotorch version

build:
	$(GO) build ./cmd/gotorch/

build-cross:
	CGO_ENABLED=0 GOOS=windows GOARCH=amd64 $(GO) build ./cmd/gotorch/
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 $(GO) build ./cmd/gotorch/
	CGO_ENABLED=0 GOOS=linux GOARCH=arm64 $(GO) build ./cmd/gotorch/
