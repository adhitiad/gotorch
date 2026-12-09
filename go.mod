module github.com/adhitiad/gotorch

go 1.27

retract (
	v1.0.1 // hanya memuat arahan retract; bukan rilis yang didukung
	v1.0.0 // dipublikasikan sebelum waktunya; gunakan v0.2.7
)

require (
	github.com/ebitengine/purego v0.11.3
	golang.org/x/sys v0.50.0
)
