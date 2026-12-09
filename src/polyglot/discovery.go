package polyglot

import (
	"context"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// Discover menilai semua advertisement dari satu sumber terhadap
// kebutuhan host yang sama. Discovery adalah penilaian murni:
//
//   - setiap advertisement dinilai independen; iklan rusak tidak
//     menghentikan iklan lain dan tidak pernah menjadi compatible;
//   - AdapterID duplikat hanya dinilai pada kemunculan pertama,
//     kemunculan berikutnya incompatible dengan ReasonDuplicateAdapterID;
//   - hasil terurut stabil berdasarkan AdapterID, sehingga dua
//     discovery atas sumber yang sama menghasilkan urutan yang sama;
//   - jumlah advertisement melebihi MaxAdvertisements menggagalkan
//     discovery secara keseluruhan (gagal-tertutup), bukan penilaian
//     parsial.
//
// Error hanya untuk kesalahan pemanggil/sumber: konteks batal, sumber
// nil, kebutuhan host tidak valid, atau sumber gagal memasok data.
func Discover(ctx context.Context, source AdvertisementSource, host HostRequirements) ([]NegotiationResult, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if source == nil {
		return nil, fmt.Errorf("%w: nil advertisement source", errs.ErrInvalidArgument)
	}
	if err := host.Validate(); err != nil {
		return nil, fmt.Errorf("host requirements: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ads, err := source.Advertisements(ctx)
	if err != nil {
		return nil, fmt.Errorf("advertisement source: %w", err)
	}
	if len(ads) > MaxAdvertisements {
		return nil, fmt.Errorf("%w: advertisements exceed %d", errs.ErrResourceExhausted, MaxAdvertisements)
	}
	results := make([]NegotiationResult, 0, len(ads))
	seen := make(map[string]struct{}, len(ads))
	for _, adv := range ads {
		if validToken(adv.AdapterID, MaxAdapterIDBytes) {
			if _, duplicate := seen[adv.AdapterID]; duplicate {
				results = append(results, NegotiationResult{
					Status:    NegotiationIncompatible,
					AdapterID: adv.AdapterID,
					Reasons:   []string{ReasonDuplicateAdapterID},
					Fallback:  host.Fallback,
				})
				continue
			}
			seen[adv.AdapterID] = struct{}{}
		}
		result, err := Negotiate(adv, host)
		if err != nil {
			// Host sudah tervalidasi di atas; kegagalan di sini adalah
			// kesalahan internal, bukan kegagalan satu adapter.
			return nil, err
		}
		results = append(results, result)
	}
	sort.SliceStable(results, func(i, j int) bool {
		return results[i].AdapterID < results[j].AdapterID
	})
	return results, nil
}
