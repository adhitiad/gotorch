GO ?= go

.PHONY: fmt test race vet check bench examples docs-check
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

examples:
	$(GO) run ./cmd/examples inference
	$(GO) run ./cmd/examples training
	$(GO) run ./cmd/examples distributed

docs-check:
	pwsh -NoProfile -File .github/scripts/validate-docs.ps1

run:
	$(GO) run ./cmd/gotorch version

build:
	$(GO) build ./cmd/gotorch/

build-cross:
	CGO_ENABLED=0 GOOS=windows GOARCH=amd64 $(GO) build ./cmd/gotorch/
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 $(GO) build ./cmd/gotorch/
	CGO_ENABLED=0 GOOS=linux GOARCH=arm64 $(GO) build ./cmd/gotorch/
