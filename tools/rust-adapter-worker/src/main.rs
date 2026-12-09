//! Worker compute Rust opsional untuk GoTorch.
//!
//! Berbicara protokol wire adapterproto v1 yang sama dengan worker Go:
//! handshake terautentikasi, advertisement polyglot, lalu panggilan
//! operasi berbingkai dengan payload tensor contiguous. Subset operasi
//! v1 hanya `tensor.matmul.f32` dan `tensor.matmul.f64`
//! (rank-2, contiguous row-major).
//!
//! Worker ini sengaja std-only: tidak ada dependensi crate, tidak ada
//! FFI, dan tidak ada kode yang dimuat dari jaringan. Token autentikasi
//! dibaca dari environment GOTORCH_ADAPTER_TOKEN saat startup; tanpa
//! token worker menolak mulai. Setiap connection ditangani satu thread
//! secara sekuensial (satu panggilan berjalan per connection); frame
//! cancel yang tiba di tengah komputasi diabaikan karena komputasi
//! sekuensial tidak dapat disela — client yang membatalkan menutup
//! panggilan di sisinya dan hasil yang terlambat dibuang.

use std::env;
use std::io::{self, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::exit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Batas koneksi konkuren. Connection ke-65+ langsung ditutup tanpa
/// handshake; thread per-connection tidak pernah tumbuh tak terbatas
/// karena banjir connection dari peer tak tepercaya.
const MAX_CONNECTIONS: usize = 64;

struct ConnGuard(Arc<AtomicUsize>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

const PROTOCOL_VERSION: i64 = 1;
const ADAPTER_ID: &str = "rust-matmul-worker-1";
const OPERATION: &str = "tensor.matmul.f32";
const OPERATION_F64: &str = "tensor.matmul.f64";
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;
const CHUNK_BYTES: usize = 1024 * 1024;

// ---------- SHA-256 (implementasi standar FIPS 180-4, std-only) ----------

const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bitlen = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for value in h {
        out.push_str(&format!("{:08x}", value));
    }
    out
}

// ---------- JSON field extraction minimal untuk header produksi Go ----------

fn find_value_start(json: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{}\"", key);
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let mut idx = pos + needle.len() + colon + 1;
    let bytes = json.as_bytes();
    while idx < bytes.len() && (bytes[idx] == b' ' || bytes[idx] == b'\t') {
        idx += 1;
    }
    Some(idx)
}

fn field_str(json: &str, key: &str) -> Option<String> {
    let start = find_value_start(json, key)?;
    let bytes = json.as_bytes();
    if start >= bytes.len() || bytes[start] != b'"' {
        return None;
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => return Some(out),
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    break;
                }
                match bytes[i] {
                    b'n' => out.push('\n'),
                    b't' => out.push('\t'),
                    b'r' => out.push('\r'),
                    b'u' if i + 4 < bytes.len() => {
                        let hex = &json[i + 1..i + 5];
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            out.push(char::from_u32(cp).unwrap_or('?'));
                        }
                        i += 4;
                    }
                    other => out.push(other as char),
                }
            }
            _ => {
                // UTF-8 safe enough for the ASCII tokens this protocol carries.
                out.push(bytes[i] as char);
            }
        }
        i += 1;
    }
    None
}

fn field_int(json: &str, key: &str) -> Option<i64> {
    let start = find_value_start(json, key)?;
    let rest = &json[start..];
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '-'))
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<i64>().ok()
}

fn find_all_ints(json: &str, key: &str) -> Vec<i64> {
    let needle = format!("\"{}\"", key);
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(rel) = json[from..].find(&needle) {
        let pos = from + rel;
        if let Some(start) = find_value_start(&json[pos..], key) {
            let rest = &json[pos + start..];
            let end = rest
                .find(|c: char| !(c.is_ascii_digit() || c == '-'))
                .unwrap_or(rest.len());
            if end > 0 {
                if let Ok(value) = rest[..end].parse::<i64>() {
                    out.push(value);
                }
            }
            from = pos + start + end.max(1);
        } else {
            break;
        }
    }
    out
}

fn find_all_shapes(json: &str) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(rel) = json[from..].find("\"shape\"") {
        let pos = from + rel;
        if let Some(start) = find_value_start(&json[pos..], "shape") {
            let abs = pos + start;
            if json[abs..].starts_with('[') {
                if let Some(close) = json[abs..].find(']') {
                    let inner = &json[abs + 1..abs + close];
                    let mut dims = Vec::new();
                    for part in inner.split(',') {
                        let part = part.trim();
                        if !part.is_empty() {
                            if let Ok(value) = part.parse::<i64>() {
                                dims.push(value);
                            }
                        }
                    }
                    out.push(dims);
                    from = abs + close + 1;
                    continue;
                }
            }
        }
        break;
    }
    out
}

fn find_all_strings(json: &str, key: &str) -> Vec<String> {
    let needle = format!("\"{}\"", key);
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(rel) = json[from..].find(&needle) {
        let pos = from + rel;
        if let Some(start) = find_value_start(&json[pos..], key) {
            let abs = pos + start;
            // Reuse the single-field parser on the remaining suffix.
            let suffix = format!("{{\"{}\":{}", key, &json[abs..]);
            if let Some(value) = field_str(&suffix, key) {
                out.push(value);
            }
            from = abs + 1;
        } else {
            break;
        }
    }
    out
}

fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

// ---------- Framing ----------

fn write_frame(writer: &mut BufWriter<TcpStream>, header_json: &str, payload: &[u8]) -> io::Result<()> {
    let header = header_json.as_bytes();
    if header.len() > MAX_HEADER_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "header too large"));
    }
    writer.write_all(&(header.len() as u32).to_be_bytes())?;
    writer.write_all(header)?;
    if !payload.is_empty() {
        writer.write_all(payload)?;
    }
    writer.flush()
}

fn read_frame(stream: &mut TcpStream) -> io::Result<Option<(String, Vec<u8>)>> {
    let mut len_buf = [0u8; 4];
    match stream.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let header_len = u32::from_be_bytes(len_buf) as usize;
    if header_len > MAX_HEADER_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "header too large"));
    }
    let mut header_bytes = vec![0u8; header_len];
    stream.read_exact(&mut header_bytes)?;
    let header = String::from_utf8_lossy(&header_bytes).into_owned();
    let payload_len = field_int(&header, "payload_len").unwrap_or(0);
    if payload_len < 0 || payload_len as usize > MAX_PAYLOAD_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "payload too large"));
    }
    let mut payload = vec![0u8; payload_len as usize];
    if payload_len > 0 {
        stream.read_exact(&mut payload)?;
    }
    Ok(Some((header, payload)))
}

fn send_error(writer: &mut BufWriter<TcpStream>, request_id: &str, code: &str, message: &str) {
    let header = format!(
        "{{\"kind\":\"error\",\"protocol_version\":1,\"request_id\":\"{}\",\"payload_len\":0,\"error_code\":\"{}\",\"error_message\":\"{}\"}}",
        json_escape(request_id),
        json_escape(code),
        json_escape(message)
    );
    let _ = write_frame(writer, &header, &[]);
}

fn send_message(
    writer: &mut BufWriter<TcpStream>,
    kind: &str,
    request_id: &str,
    operation: &str,
    payload: &[u8],
) -> io::Result<()> {
    let digest = sha256_hex(payload);
    let total = payload.len();
    let chunk_count = if total <= CHUNK_BYTES {
        1
    } else {
        (total + CHUNK_BYTES - 1) / CHUNK_BYTES
    };
    let first_len = total.min(CHUNK_BYTES);
    let header = format!(
        "{{\"kind\":\"{}\",\"protocol_version\":1,\"request_id\":\"{}\",\"operation\":\"{}\",\"seq\":0,\"chunk_count\":{},\"payload_len\":{},\"total_payload_len\":{},\"payload_sha256\":\"{}\"}}",
        kind,
        json_escape(request_id),
        json_escape(operation),
        chunk_count,
        first_len,
        total,
        digest
    );
    write_frame(writer, &header, &payload[..first_len])?;
    let mut offset = first_len;
    for seq in 1..chunk_count {
        let end = (offset + CHUNK_BYTES).min(total);
        let chunk_header = format!(
            "{{\"kind\":\"chunk\",\"protocol_version\":1,\"request_id\":\"{}\",\"seq\":{},\"chunk_count\":{},\"payload_len\":{}}}",
            json_escape(request_id),
            seq,
            chunk_count,
            end - offset
        );
        write_frame(writer, &chunk_header, &payload[offset..end])?;
        offset = end;
    }
    Ok(())
}

// ---------- Operasi: matmul f32 rank-2 contiguous ----------

struct TensorData {
    offset: usize,
    length: usize,
}

fn decode_f32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn matmul_f32(a: &[f32], rows_a: usize, inner: usize, b: &[f32], cols_b: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows_a * cols_b];
    // Loop order i,k,j: baris B dan C diakses contiguous pada loop dalam,
    // yang diizinkan compiler untuk autovectorisasi.
    for i in 0..rows_a {
        for k in 0..inner {
            let aik = a[i * inner + k];
            let b_row = &b[k * cols_b..(k + 1) * cols_b];
            let c_row = &mut out[i * cols_b..(i + 1) * cols_b];
            for j in 0..cols_b {
                c_row[j] += aik * b_row[j];
            }
        }
    }
    out
}

fn decode_f64(data: &[u8]) -> Vec<f64> {
    data.chunks_exact(8)
        .map(|chunk| f64::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7]]))
        .collect()
}

fn matmul_f64(a: &[f64], rows_a: usize, inner: usize, b: &[f64], cols_b: usize) -> Vec<f64> {
    let mut out = vec![0f64; rows_a * cols_b];
    for i in 0..rows_a {
        for k in 0..inner {
            let aik = a[i * inner + k];
            let b_row = &b[k * cols_b..(k + 1) * cols_b];
            let c_row = &mut out[i * cols_b..(i + 1) * cols_b];
            for j in 0..cols_b {
                c_row[j] += aik * b_row[j];
            }
        }
    }
    out
}

fn encode_result_blob(shape: [i64; 2], dtype_name: &str, data: &[u8]) -> Vec<u8> {
    let meta = format!(
        "[{{\"meta\":{{\"shape\":[{},{}],\"dtype\":\"{}\",\"layout\":\"contiguous\"}},\"offset\":0,\"length\":{}}}]",
        shape[0],
        shape[1],
        dtype_name,
        data.len()
    );
    let mut blob = Vec::with_capacity(4 + meta.len() + data.len());
    blob.extend_from_slice(&(meta.len() as u32).to_be_bytes());
    blob.extend_from_slice(meta.as_bytes());
    blob.extend_from_slice(data);
    blob
}

fn execute_call(writer: &mut BufWriter<TcpStream>, header: &str, payload: Vec<u8>) {
    let request_id = field_str(header, "request_id").unwrap_or_default();
    let operation = field_str(header, "operation").unwrap_or_default();
    let (dtype_name, width): (&str, i64) = match operation.as_str() {
        OPERATION => ("float32", 4),
        OPERATION_F64 => ("float64", 8),
        _ => {
            send_error(writer, &request_id, "unsupported-operation", "operation not advertised by this worker");
            return;
        }
    };
    if payload.len() < 4 {
        send_error(writer, &request_id, "invalid-request", "tensor payload truncated");
        return;
    }
    let meta_len = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    if 4 + meta_len > payload.len() {
        send_error(writer, &request_id, "invalid-request", "tensor metadata out of range");
        return;
    }
    let meta_json = String::from_utf8_lossy(&payload[4..4 + meta_len]).into_owned();
    let data = &payload[4 + meta_len..];
    let shapes = find_all_shapes(&meta_json);
    let dtypes = find_all_strings(&meta_json, "dtype");
    let offsets = find_all_ints(&meta_json, "offset");
    let lengths = find_all_ints(&meta_json, "length");
    if shapes.len() != 2 || dtypes.len() != 2 || offsets.len() != 2 || lengths.len() != 2 {
        send_error(writer, &request_id, "invalid-request", "expected exactly two input tensors");
        return;
    }
    if dtypes.iter().any(|d| d != dtype_name) {
        send_error(writer, &request_id, "unsupported-operation", &format!("only {} tensors are supported by this worker", dtype_name));
        return;
    }
    if shapes[0].len() != 2 || shapes[1].len() != 2 {
        send_error(writer, &request_id, "invalid-request", "matmul inputs must be rank 2");
        return;
    }
    let (m, k) = (shapes[0][0], shapes[0][1]);
    let (k2, n) = (shapes[1][0], shapes[1][1]);
    if m <= 0 || k <= 0 || n <= 0 || k != k2 {
        send_error(writer, &request_id, "invalid-request", "matmul dimensions are inconsistent");
        return;
    }
    let mut tensors: Vec<TensorData> = Vec::with_capacity(2);
    for idx in 0..2 {
        let offset = offsets[idx] as usize;
        let length = lengths[idx] as usize;
        if offsets[idx] < 0 || lengths[idx] < 0 || offset > data.len() || length > data.len() - offset {
            send_error(writer, &request_id, "invalid-request", "tensor data range out of bounds");
            return;
        }
        let expected = shapes[idx][0]
            .checked_mul(shapes[idx][1])
            .and_then(|elements| elements.checked_mul(width));
        if expected != Some(length as i64) {
            send_error(writer, &request_id, "invalid-request", "tensor length does not match shape");
            return;
        }
        tensors.push(TensorData { offset, length });
    }
    let out_bytes: Vec<u8> = if width == 4 {
        let a = decode_f32(&data[tensors[0].offset..tensors[0].offset + tensors[0].length]);
        let b = decode_f32(&data[tensors[1].offset..tensors[1].offset + tensors[1].length]);
        let out = matmul_f32(&a, m as usize, k as usize, &b, n as usize);
        let mut bytes = Vec::with_capacity(out.len() * 4);
        for value in &out {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    } else {
        let a = decode_f64(&data[tensors[0].offset..tensors[0].offset + tensors[0].length]);
        let b = decode_f64(&data[tensors[1].offset..tensors[1].offset + tensors[1].length]);
        let out = matmul_f64(&a, m as usize, k as usize, &b, n as usize);
        let mut bytes = Vec::with_capacity(out.len() * 8);
        for value in &out {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    };
    let blob = encode_result_blob([m, n], dtype_name, &out_bytes);
    if send_message(writer, "result", &request_id, &operation, &blob).is_err() {
        // Client hilang; loop connection akan berakhir saat read berikutnya.
    }
}

// ---------- Connection ----------

fn handle_conn(stream: TcpStream, token: String, active: Arc<AtomicUsize>) {
    if active.fetch_add(1, Ordering::SeqCst) + 1 > MAX_CONNECTIONS {
        active.fetch_sub(1, Ordering::SeqCst);
        return;
    }
    let _guard = ConnGuard(active);
    handle_conn_inner(stream, token);
}

fn handle_conn_inner(mut stream: TcpStream, token: String) {
    let mut writer = BufWriter::new(match stream.try_clone() {
        Ok(cloned) => cloned,
        Err(_) => return,
    });
    // Handshake wajib frame pertama.
    let first = match read_frame(&mut stream) {
        Ok(Some(frame)) => frame,
        _ => return,
    };
    let (hello, _) = first;
    if field_str(&hello, "kind").as_deref() != Some("hello") {
        send_error(&mut writer, "", "invalid-request", "first frame must be hello");
        return;
    }
    if field_int(&hello, "protocol_version") != Some(PROTOCOL_VERSION) {
        send_error(&mut writer, "", "protocol-version-mismatch", "unsupported protocol version");
        return;
    }
    if field_str(&hello, "credential").as_deref() != Some(token.as_str()) {
        send_error(&mut writer, "", "unauthorized", "invalid credential");
        return;
    }
    let ack = format!(
        "{{\"kind\":\"hello_ack\",\"protocol_version\":1,\"identity\":\"{}\",\"payload_len\":0,\"advertisement\":{{\"adapter_id\":\"{}\",\"language\":\"rust\",\"protocol_version\":1,\"implementation_version\":\"1.0.0\",\"operations\":[{{\"name\":\"{}\",\"level\":\"optional\"}},{{\"name\":\"{}\",\"level\":\"optional\"}}]}}}}",
        ADAPTER_ID, ADAPTER_ID, OPERATION, OPERATION_F64
    );
    if write_frame(&mut writer, &ack, &[]).is_err() {
        return;
    }

    loop {
        let frame = match read_frame(&mut stream) {
            Ok(Some(frame)) => frame,
            _ => return,
        };
        let (header, payload) = frame;
        let kind = field_str(&header, "kind").unwrap_or_default();
        match kind.as_str() {
            "call" => {
                let request_id = field_str(&header, "request_id").unwrap_or_default();
                let chunk_count = field_int(&header, "chunk_count").unwrap_or(1);
                let total = field_int(&header, "total_payload_len").unwrap_or(payload.len() as i64);
                let mut assembled = payload;
                let mut ok = true;
                for seq in 1..chunk_count.max(1) {
                    match read_frame(&mut stream) {
                        Ok(Some((chunk_header, chunk_payload))) => {
                            if field_str(&chunk_header, "kind").as_deref() != Some("chunk")
                                || field_int(&chunk_header, "seq") != Some(seq)
                            {
                                send_error(&mut writer, &request_id, "invalid-request", "chunk sequence out of order");
                                ok = false;
                                break;
                            }
                            assembled.extend_from_slice(&chunk_payload);
                            if assembled.len() as i64 > total {
                                send_error(&mut writer, &request_id, "invalid-request", "chunked payload exceeds declared length");
                                ok = false;
                                break;
                            }
                        }
                        _ => return,
                    }
                }
                if !ok {
                    return;
                }
                if assembled.len() as i64 != total {
                    send_error(&mut writer, &request_id, "invalid-request", "chunked payload length mismatch");
                    continue;
                }
                if let Some(expected) = field_str(&header, "payload_sha256") {
                    if !expected.is_empty() && sha256_hex(&assembled) != expected {
                        send_error(&mut writer, &request_id, "invalid-request", "payload digest mismatch");
                        continue;
                    }
                }
                execute_call(&mut writer, &header, assembled);
            }
            "cancel" => {
                // Worker sekuensial: cancel di tengah panggilan tidak
                // dapat disela; hasil yang terlambat dibuang client.
                continue;
            }
            "shutdown" => {
                let bye = "{\"kind\":\"bye\",\"protocol_version\":1,\"payload_len\":0}";
                let _ = write_frame(&mut writer, bye, &[]);
                return;
            }
            _ => {
                let request_id = field_str(&header, "request_id").unwrap_or_default();
                send_error(&mut writer, &request_id, "invalid-request", "unexpected frame kind");
                return;
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut listen: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--listen" && i + 1 < args.len() {
            listen = Some(args[i + 1].clone());
            i += 2;
        } else {
            eprintln!("usage: {} --listen <addr>", args[0]);
            exit(2);
        }
    }
    let listen = match listen {
        Some(value) => value,
        None => {
            eprintln!("usage: {} --listen <addr>", args[0]);
            exit(2);
        }
    };
    let token = match env::var("GOTORCH_ADAPTER_TOKEN") {
        Ok(value) if !value.is_empty() => value,
        _ => {
            eprintln!("GOTORCH_ADAPTER_TOKEN must be set and non-empty");
            exit(2);
        }
    };
    let listener = match TcpListener::bind(&listen) {
        Ok(listener) => listener,
        Err(err) => {
            eprintln!("bind {} failed: {}", listen, err);
            exit(1);
        }
    };
    eprintln!("rust-adapter-worker listening on {}", listen);
    let active = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let token = token.clone();
                let counter = Arc::clone(&active);
                std::thread::spawn(move || handle_conn(stream, token, counter));
            }
            Err(_) => continue,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn matmul_known_values() {
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![5.0f32, 6.0, 7.0, 8.0];
        assert_eq!(matmul_f32(&a, 2, 2, &b, 2), vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn matmul_f64_known_values() {
        let a = vec![1.5f64, 2.0, 3.0, 4.0];
        let b = vec![5.0f64, 6.0, 7.0, 8.0];
        assert_eq!(matmul_f64(&a, 2, 2, &b, 2), vec![21.5, 25.0, 43.0, 50.0]);
        assert_eq!(decode_f64(&21.5f64.to_le_bytes()), vec![21.5]);
    }

    #[test]
    fn json_field_extraction() {
        let header = "{\"kind\":\"call\",\"protocol_version\":1,\"request_id\":\"req-1\",\"payload_len\":42}";
        assert_eq!(field_str(header, "kind").as_deref(), Some("call"));
        assert_eq!(field_int(header, "payload_len"), Some(42));
        let meta = "{\"shape\":[2,3],\"dtype\":\"float32\"}";
        assert_eq!(find_all_shapes(meta), vec![vec![2, 3]]);
    }
}
