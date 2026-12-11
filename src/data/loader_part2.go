package data

import (
	"context"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/errs"
)

// Next mengembalikan batch berikutnya dalam urutan, io.EOF pada akhir epoch,
// ctx.Err() pada pembatalan, atau error worker pertama yang gagal.
func (it *BatchIterator) Next(ctx context.Context) (*Batch, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if it == nil {
		return nil, fmt.Errorf("%w: nil batch iterator", errs.ErrInvalidState)
	}
	if err := it.loadError(); err != nil {
		return nil, err
	}
	if it.explicitClose.Load() {
		return nil, fmt.Errorf("%w: batch iterator closed", errs.ErrInvalidState)
	}
	select {
	case result, ok := <-it.ordered:
		if !ok {
			// Tangkap error context sebelum cleanup membatalkan context
			// iterator sendiri. Dispatcher menutup ordered juga saat
			// pipeline dibatalkan; EOF hanya untuk penyelesaian normal.
			ctxErr := it.ctx.Err()
			it.cleanup()
			if err := it.loadError(); err != nil {
				return nil, err
			}
			if ctxErr != nil {
				it.fail(ctxErr)
				return nil, ctxErr
			}
			return nil, io.EOF
		}
		return result.batch, nil
	case <-ctx.Done():
		// Jangan menunggu worker di sini: Next harus kembali segera saat
		// pembatalan; Close adalah titik sinkronisasi yang menunggu worker
		// keluar (read yang sedang berjalan tidak dapat diinterrupt).
		it.fail(ctx.Err())
		return nil, ctx.Err()
	case <-it.ctx.Done():
		if err := it.loadError(); err != nil {
			return nil, err
		}
		if err := ctx.Err(); err != nil {
			it.fail(err)
			return nil, err
		}
		err := it.ctx.Err()
		it.fail(err)
		return nil, err
	}
}

// Close menghentikan pipeline dan menunggu semua worker keluar. Pemanggilan
// berulang tidak melakukan apa-apa dan tidak mengembalikan error.
func (it *BatchIterator) Close() error {
	if it == nil {
		return fmt.Errorf("%w: nil batch iterator", errs.ErrInvalidState)
	}
	it.explicitClose.Store(true)
	it.cleanup()
	return nil
}

func (it *BatchIterator) fail(err error) {
	it.mu.Lock()
	if it.err == nil {
		it.err = fmt.Errorf("data loader stopped: %w", err)
	}
	it.mu.Unlock()
	it.cancel()
}

func (it *BatchIterator) loadError() error {
	it.mu.Lock()
	defer it.mu.Unlock()
	return it.err
}

func (it *BatchIterator) cleanup() {
	it.once.Do(func() {
		it.cancel()
		it.wg.Wait()
	})
}
