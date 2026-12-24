//! AES-CTR Unauthenticated Stream Cipher
//!
//! Implementation of AES in Counter (CTR) mode as defined in
//! [NIST SP 800-38A Section 6.5][sp800-38a] and [RFC 3686][rfc3686].
//!
//! CTR mode turns the AES block cipher into a stream cipher by encrypting
//! successive counter blocks and XORing the resulting keystream with the
//! plaintext (or ciphertext). Because XOR is its own inverse, there is a
//! single operation — [`process`](AesCtr128::process) and its in-place
//! counterpart [`process_mut`](AesCtr128::process_mut) — used for both
//! encryption and decryption.
//!
//! # Security Warning
//!
//! **AES-CTR is an unauthenticated stream cipher.** It provides confidentiality
//! only and offers **no** integrity or authenticity protection: an attacker who
//! flips bits in the ciphertext flips the corresponding bits in the decrypted
//! plaintext undetected. Unless you explicitly need an unauthenticated stream
//! cipher (for instance, as a building block inside an Encrypt-then-MAC scheme
//! or to interoperate with an existing protocol), prefer an authenticated cipher
//! such as `aes_gcm` or `chacha20poly1305`.
//!
//! **Never reuse a `(key, iv)` or `(key, nonce)` pair**, and never allow the
//! counter ranges of two messages under the same key to overlap. Reusing any
//! counter block reveals the XOR of the corresponding plaintext blocks.
//!
//! # Variants
//!
//! Two counter conventions are provided, each for AES-128 and AES-256:
//!
//! * **128-bit big-endian counter** ([`AesCtr128`], [`AesCtr256`]): takes a
//!   16-byte initial counter block (IV) and increments the entire 128-bit value
//!   in big-endian order, wrapping modulo 2^128. This matches NIST SP 800-38A,
//!   OpenSSL (`aes-128-ctr` / `aes-256-ctr`), SSH (RFC 4344), and Go's
//!   `crypto/cipher.NewCTR`.
//! * **96-bit nonce + 32-bit big-endian counter** ([`AesCtr128Be32`],
//!   [`AesCtr256Be32`]): takes a 12-byte nonce and increments only the
//!   rightmost 32 bits in big-endian order, wrapping within 32 bits so the
//!   nonce prefix is never modified. This matches RFC 3686 (with initial
//!   counter `1` via [`AesCtr128Be32::new_with_counter`]) and the counter
//!   construction used by AES-GCM. Do not process more than 64 GiB (2^32
//!   blocks) with a single `(key, nonce)` pair.
//!
//! # Examples
//!
//! Encrypting and decrypting with AES-128-CTR (128-bit big-endian counter):
//!
//! ```
//! use cryptoxide::aes_ctr::AesCtr128;
//!
//! let key = [0x01u8; 16];
//! let iv = [0x02u8; 16];
//! let plaintext = b"hello world!";
//! let mut ciphertext = [0u8; 12];
//! let mut recovered = [0u8; 12];
//!
//! let mut enc = AesCtr128::new(&key, &iv);
//! enc.process(plaintext, &mut ciphertext);
//!
//! let mut dec = AesCtr128::new(&key, &iv);
//! dec.process(&ciphertext, &mut recovered);
//! assert_eq!(&recovered, plaintext);
//! ```
//!
//! Using the 96-bit nonce + 32-bit counter variant with RFC 3686 initial counter `1`:
//!
//! ```
//! use cryptoxide::aes_ctr::AesCtr256Be32;
//!
//! let key = [0x01u8; 32];
//! let nonce = [0x02u8; 12];
//! let mut data = *b"hello world!";
//!
//! let mut cipher = AesCtr256Be32::new_with_counter(&key, &nonce, 1);
//! cipher.process_mut(&mut data);
//!
//! // Rewind to the start of the stream and decrypt in place.
//! cipher.seek(0);
//! cipher.process_mut(&mut data);
//! assert_eq!(&data, b"hello world!");
//! ```
//!
//! [sp800-38a]: https://csrc.nist.gov/publications/detail/sp/800-38a/final
//! [rfc3686]: https://www.rfc-editor.org/rfc/rfc3686

use crate::aes::{Aes128, Aes256, BLOCK_BYTES, PARALLEL_BLOCKS};
use crate::cryptoutil::{xor_keystream_mut, zero};

/// Size of the nonce prefix for the 32-bit counter variants (`AesCtr*Be32`), in bytes.
const NONCE_BYTES: usize = BLOCK_BYTES - 4;

/// Maximum stream length in bytes representable by a 32-bit block counter (2^32 * 16 = 64 GiB).
const MAX_BE32_BYTES: u64 = (u32::MAX as u64 + 1) * (BLOCK_BYTES as u64);

/// XOR a block (or partial block) of keystream into `input`, writing to `output`.
#[inline(always)]
fn xor_block(input: &[u8], keystream: &[u8; BLOCK_BYTES], output: &mut [u8]) {
    for ((out, inp), ks) in output.iter_mut().zip(input).zip(keystream) {
        *out = *inp ^ *ks;
    }
}

/// Internal block-encryption interface allowing `CtrCore` to monomorphize over
/// `Aes128` and `Aes256` (and an identity cipher in tests) without dynamic dispatch.
trait BlockEncryptor: Clone {
    fn encrypt_block(&self, block: &[u8; BLOCK_BYTES]) -> [u8; BLOCK_BYTES];

    fn encrypt_blocks(
        &self,
        blocks: &[[u8; BLOCK_BYTES]; PARALLEL_BLOCKS],
    ) -> [[u8; BLOCK_BYTES]; PARALLEL_BLOCKS];
}

impl BlockEncryptor for Aes128 {
    #[inline]
    fn encrypt_block(&self, block: &[u8; BLOCK_BYTES]) -> [u8; BLOCK_BYTES] {
        Aes128::encrypt_block(self, block)
    }

    #[inline]
    fn encrypt_blocks(
        &self,
        blocks: &[[u8; BLOCK_BYTES]; PARALLEL_BLOCKS],
    ) -> [[u8; BLOCK_BYTES]; PARALLEL_BLOCKS] {
        Aes128::encrypt_blocks(self, blocks)
    }
}

impl BlockEncryptor for Aes256 {
    #[inline]
    fn encrypt_block(&self, block: &[u8; BLOCK_BYTES]) -> [u8; BLOCK_BYTES] {
        Aes256::encrypt_block(self, block)
    }

    #[inline]
    fn encrypt_blocks(
        &self,
        blocks: &[[u8; BLOCK_BYTES]; PARALLEL_BLOCKS],
    ) -> [[u8; BLOCK_BYTES]; PARALLEL_BLOCKS] {
        Aes256::encrypt_blocks(self, blocks)
    }
}

/// Internal counter block generator strategy.
trait Counter: Clone {
    fn next_block(&mut self) -> [u8; BLOCK_BYTES];
    fn next_blocks(&mut self) -> [[u8; BLOCK_BYTES]; PARALLEL_BLOCKS];
}

/// Full 128-bit big-endian counter (NIST SP 800-38A / OpenSSL / SSH convention).
#[derive(Clone)]
struct Counter128 {
    initial: u128,
    current: u128,
}

impl Counter128 {
    fn new(iv: &[u8; BLOCK_BYTES]) -> Self {
        let initial = u128::from_be_bytes(*iv);
        Self {
            initial,
            current: initial,
        }
    }

    #[inline]
    fn set_offset(&mut self, block_offset: u64) {
        self.current = self.initial.wrapping_add(u128::from(block_offset));
    }
}

impl Counter for Counter128 {
    #[inline]
    fn next_block(&mut self) -> [u8; BLOCK_BYTES] {
        let block = self.current.to_be_bytes();
        self.current = self.current.wrapping_add(1);
        block
    }

    #[inline]
    fn next_blocks(&mut self) -> [[u8; BLOCK_BYTES]; PARALLEL_BLOCKS] {
        let base = self.current;
        let blocks = core::array::from_fn(|i| base.wrapping_add(i as u128).to_be_bytes());
        self.current = base.wrapping_add(PARALLEL_BLOCKS as u128);
        blocks
    }
}

/// 96-bit fixed nonce prefix + 32-bit big-endian counter wrapping within 32 bits.
#[derive(Clone)]
struct Counter32 {
    nonce: [u8; NONCE_BYTES],
    initial: u32,
    current: u32,
}

impl Counter32 {
    fn new(nonce: &[u8; NONCE_BYTES], initial: u32) -> Self {
        Self {
            nonce: *nonce,
            initial,
            current: initial,
        }
    }

    #[inline]
    fn set_offset(&mut self, block_offset: u32) {
        self.current = self.initial.wrapping_add(block_offset);
    }

    #[inline]
    fn block(&self, counter: u32) -> [u8; BLOCK_BYTES] {
        let mut block = [0u8; BLOCK_BYTES];
        block[..NONCE_BYTES].copy_from_slice(&self.nonce);
        block[NONCE_BYTES..].copy_from_slice(&counter.to_be_bytes());
        block
    }
}

impl Counter for Counter32 {
    #[inline]
    fn next_block(&mut self) -> [u8; BLOCK_BYTES] {
        let block = self.block(self.current);
        self.current = self.current.wrapping_add(1);
        block
    }

    #[inline]
    fn next_blocks(&mut self) -> [[u8; BLOCK_BYTES]; PARALLEL_BLOCKS] {
        let base = self.current;
        let blocks = core::array::from_fn(|i| self.block(base.wrapping_add(i as u32)));
        self.current = base.wrapping_add(PARALLEL_BLOCKS as u32);
        blocks
    }
}

/// Shared CTR stream engine parameterized by block cipher and counter strategy.
#[derive(Clone)]
struct CtrCore<C: BlockEncryptor, K: Counter> {
    cipher: C,
    counter: K,
    /// Buffered keystream from the last partial block (or byte-level seek).
    buffer: [u8; BLOCK_BYTES],
    /// Next unread byte in `buffer` (`BLOCK_BYTES` when empty).
    buffer_pos: usize,
}

impl<C: BlockEncryptor, K: Counter> Drop for CtrCore<C, K> {
    fn drop(&mut self) {
        zero(&mut self.buffer);
    }
}

impl<C: BlockEncryptor, K: Counter> CtrCore<C, K> {
    fn new(cipher: C, counter: K) -> Self {
        Self {
            cipher,
            counter,
            buffer: [0u8; BLOCK_BYTES],
            buffer_pos: BLOCK_BYTES,
        }
    }

    fn process(&mut self, input: &[u8], output: &mut [u8]) {
        assert_eq!(
            input.len(),
            output.len(),
            "aes_ctr::process requires input and output of the same size"
        );

        // Consume any buffered keystream left over from a previous call or byte-level seek.
        let leftover = core::cmp::min(BLOCK_BYTES - self.buffer_pos, input.len());
        let buffered = &self.buffer[self.buffer_pos..self.buffer_pos + leftover];
        for ((out, inp), ks) in output.iter_mut().zip(input).zip(buffered) {
            *out = *inp ^ *ks;
        }
        self.buffer_pos += leftover;
        let input = &input[leftover..];
        let output = &mut output[leftover..];

        // Bulk fast path: process PARALLEL_BLOCKS blocks per cipher call.
        let (input_groups, input) = input.as_chunks::<{ BLOCK_BYTES * PARALLEL_BLOCKS }>();
        let (output_groups, output) = output.as_chunks_mut::<{ BLOCK_BYTES * PARALLEL_BLOCKS }>();
        for (input, output) in input_groups.iter().zip(output_groups.iter_mut()) {
            let keystream = self.cipher.encrypt_blocks(&self.counter.next_blocks());
            let (in_blocks, _) = input.as_chunks::<BLOCK_BYTES>();
            let (out_blocks, _) = output.as_chunks_mut::<BLOCK_BYTES>();
            for (ks, (inp, out)) in keystream
                .iter()
                .zip(in_blocks.iter().zip(out_blocks.iter_mut()))
            {
                xor_block(inp, ks, out);
            }
        }

        // Remaining 0..PARALLEL_BLOCKS-1 full blocks.
        let (in_blocks, input) = input.as_chunks::<BLOCK_BYTES>();
        let (out_blocks, output) = output.as_chunks_mut::<BLOCK_BYTES>();
        for (inp, out) in in_blocks.iter().zip(out_blocks.iter_mut()) {
            let keystream = self.cipher.encrypt_block(&self.counter.next_block());
            xor_block(inp, &keystream, out);
        }

        // Final partial block: save the unused keystream bytes for the next call.
        if !input.is_empty() {
            let keystream = self.cipher.encrypt_block(&self.counter.next_block());
            xor_block(input, &keystream, output);
            self.buffer = keystream;
            self.buffer_pos = input.len();
        }
    }

    fn process_mut(&mut self, data: &mut [u8]) {
        // Consume any buffered keystream left over from a previous call or byte-level seek.
        let leftover = core::cmp::min(BLOCK_BYTES - self.buffer_pos, data.len());
        let buffered = &self.buffer[self.buffer_pos..self.buffer_pos + leftover];
        xor_keystream_mut(&mut data[..leftover], buffered);
        self.buffer_pos += leftover;
        let data = &mut data[leftover..];

        // Bulk fast path: process PARALLEL_BLOCKS blocks per cipher call.
        let (groups, data) = data.as_chunks_mut::<{ BLOCK_BYTES * PARALLEL_BLOCKS }>();
        for group in groups {
            let keystream = self.cipher.encrypt_blocks(&self.counter.next_blocks());
            let (blocks, _) = group.as_chunks_mut::<BLOCK_BYTES>();
            for (ks, block) in keystream.iter().zip(blocks.iter_mut()) {
                xor_keystream_mut(block, ks);
            }
        }

        // Remaining 0..PARALLEL_BLOCKS-1 full blocks.
        let (blocks, data) = data.as_chunks_mut::<BLOCK_BYTES>();
        for block in blocks {
            let keystream = self.cipher.encrypt_block(&self.counter.next_block());
            xor_keystream_mut(block, &keystream);
        }

        // Final partial block: save the unused keystream bytes for the next call.
        if !data.is_empty() {
            let keystream = self.cipher.encrypt_block(&self.counter.next_block());
            xor_keystream_mut(data, &keystream);
            self.buffer = keystream;
            self.buffer_pos = data.len();
        }
    }
}

impl<C: BlockEncryptor> CtrCore<C, Counter128> {
    fn seek(&mut self, block: u64) {
        self.counter.set_offset(block);
        zero(&mut self.buffer);
        self.buffer_pos = BLOCK_BYTES;
    }

    fn seek_bytes(&mut self, byte_offset: u64) {
        let block = byte_offset / BLOCK_BYTES as u64;
        let rem = (byte_offset % BLOCK_BYTES as u64) as usize;
        self.counter.set_offset(block);
        if rem == 0 {
            zero(&mut self.buffer);
            self.buffer_pos = BLOCK_BYTES;
        } else {
            self.buffer = self.cipher.encrypt_block(&self.counter.next_block());
            self.buffer_pos = rem;
        }
    }
}

impl<C: BlockEncryptor> CtrCore<C, Counter32> {
    fn seek(&mut self, block: u32) {
        self.counter.set_offset(block);
        zero(&mut self.buffer);
        self.buffer_pos = BLOCK_BYTES;
    }

    fn seek_bytes(&mut self, byte_offset: u64) {
        assert!(
            byte_offset < MAX_BE32_BYTES,
            "byte offset {byte_offset} exceeds 32-bit counter range (64 GiB)"
        );
        let block = (byte_offset / BLOCK_BYTES as u64) as u32;
        let rem = (byte_offset % BLOCK_BYTES as u64) as usize;
        self.counter.set_offset(block);
        if rem == 0 {
            zero(&mut self.buffer);
            self.buffer_pos = BLOCK_BYTES;
        } else {
            self.buffer = self.cipher.encrypt_block(&self.counter.next_block());
            self.buffer_pos = rem;
        }
    }
}

/// AES-128-CTR unauthenticated stream cipher with a 128-bit big-endian counter.
///
/// Uses a 128-bit key and a 16-byte initial counter block (IV), incrementing
/// the full 128-bit counter in big-endian order (wrapping modulo 2^128) as
/// specified in NIST SP 800-38A.
///
/// # Security Warning
///
/// AES-CTR is **unauthenticated** (confidentiality only). Never reuse a
/// `(key, iv)` pair or let counter ranges overlap under the same key.
#[derive(Clone)]
pub struct AesCtr128 {
    core: CtrCore<Aes128, Counter128>,
}

impl AesCtr128 {
    /// Create a new AES-128-CTR stream cipher from a 128-bit key and 16-byte IV.
    pub fn new(key: &[u8; 16], iv: &[u8; 16]) -> Self {
        Self::from_cipher(Aes128::new(key), iv)
    }

    /// Create a new AES-128-CTR stream cipher from a pre-expanded [`Aes128`]
    /// block cipher and a 16-byte IV.
    ///
    /// Useful when encrypting multiple messages under the same key with
    /// distinct IVs without repeating key expansion.
    pub fn from_cipher(cipher: Aes128, iv: &[u8; 16]) -> Self {
        Self {
            core: CtrCore::new(cipher, Counter128::new(iv)),
        }
    }

    /// Seek the stream to a specific 16-byte block offset relative to the
    /// initial IV.
    ///
    /// `seek(0)` resets the stream to the initial IV.
    pub fn seek(&mut self, block: u64) {
        self.core.seek(block);
    }

    /// Seek the stream to an arbitrary byte offset relative to the initial IV.
    ///
    /// `seek_bytes(0)` resets the stream to the initial IV, and
    /// `seek_bytes(block * 16)` is equivalent to [`seek(block)`](Self::seek).
    pub fn seek_bytes(&mut self, byte_offset: u64) {
        self.core.seek_bytes(byte_offset);
    }

    /// Process `input` through the cipher, XORing with the keystream into `output`.
    ///
    /// To extract raw keystream bytes, pass an all-zero `input` slice.
    ///
    /// # Panics
    ///
    /// Panics if `input.len() != output.len()`.
    pub fn process(&mut self, input: &[u8], output: &mut [u8]) {
        self.core.process(input, output);
    }

    /// Process `data` in place, XORing with the keystream.
    ///
    /// To extract raw keystream bytes, pass an all-zero buffer.
    pub fn process_mut(&mut self, data: &mut [u8]) {
        self.core.process_mut(data);
    }
}

/// AES-256-CTR unauthenticated stream cipher with a 128-bit big-endian counter.
///
/// Uses a 256-bit key and a 16-byte initial counter block (IV), incrementing
/// the full 128-bit counter in big-endian order (wrapping modulo 2^128) as
/// specified in NIST SP 800-38A.
///
/// # Security Warning
///
/// AES-CTR is **unauthenticated** (confidentiality only). Never reuse a
/// `(key, iv)` pair or let counter ranges overlap under the same key.
#[derive(Clone)]
pub struct AesCtr256 {
    core: CtrCore<Aes256, Counter128>,
}

impl AesCtr256 {
    /// Create a new AES-256-CTR stream cipher from a 256-bit key and 16-byte IV.
    pub fn new(key: &[u8; 32], iv: &[u8; 16]) -> Self {
        Self::from_cipher(Aes256::new(key), iv)
    }

    /// Create a new AES-256-CTR stream cipher from a pre-expanded [`Aes256`]
    /// block cipher and a 16-byte IV.
    ///
    /// Useful when encrypting multiple messages under the same key with
    /// distinct IVs without repeating key expansion.
    pub fn from_cipher(cipher: Aes256, iv: &[u8; 16]) -> Self {
        Self {
            core: CtrCore::new(cipher, Counter128::new(iv)),
        }
    }

    /// Seek the stream to a specific 16-byte block offset relative to the
    /// initial IV.
    ///
    /// `seek(0)` resets the stream to the initial IV.
    pub fn seek(&mut self, block: u64) {
        self.core.seek(block);
    }

    /// Seek the stream to an arbitrary byte offset relative to the initial IV.
    ///
    /// `seek_bytes(0)` resets the stream to the initial IV, and
    /// `seek_bytes(block * 16)` is equivalent to [`seek(block)`](Self::seek).
    pub fn seek_bytes(&mut self, byte_offset: u64) {
        self.core.seek_bytes(byte_offset);
    }

    /// Process `input` through the cipher, XORing with the keystream into `output`.
    ///
    /// To extract raw keystream bytes, pass an all-zero `input` slice.
    ///
    /// # Panics
    ///
    /// Panics if `input.len() != output.len()`.
    pub fn process(&mut self, input: &[u8], output: &mut [u8]) {
        self.core.process(input, output);
    }

    /// Process `data` in place, XORing with the keystream.
    ///
    /// To extract raw keystream bytes, pass an all-zero buffer.
    pub fn process_mut(&mut self, data: &mut [u8]) {
        self.core.process_mut(data);
    }
}

/// AES-128-CTR unauthenticated stream cipher with a 96-bit nonce and 32-bit
/// big-endian counter.
///
/// Counter blocks are formatted as `nonce (12 bytes) || counter (4 bytes, big-endian)`.
/// The 32-bit counter wraps within its 32 bits, leaving the 96-bit nonce untouched.
///
/// [`AesCtr128Be32::new`] initializes the counter to `0`. For protocols that
/// start at a non-zero counter (such as RFC 3686, which starts at `1`), use
/// [`AesCtr128Be32::new_with_counter`].
///
/// # Security Warning
///
/// AES-CTR is **unauthenticated** (confidentiality only). Never reuse a
/// `(key, nonce)` pair, and do not process more than 64 GiB (2^32 blocks) per
/// `(key, nonce)` pair, as the 32-bit counter will wrap and repeat keystream.
#[derive(Clone)]
pub struct AesCtr128Be32 {
    core: CtrCore<Aes128, Counter32>,
}

impl AesCtr128Be32 {
    /// Create a new AES-128-CTR (32-bit counter) cipher starting at counter `0`.
    pub fn new(key: &[u8; 16], nonce: &[u8; 12]) -> Self {
        Self::from_cipher_with_counter(Aes128::new(key), nonce, 0)
    }

    /// Create a new AES-128-CTR (32-bit counter) cipher starting at `initial_counter`.
    ///
    /// For RFC 3686, pass `initial_counter = 1`.
    pub fn new_with_counter(key: &[u8; 16], nonce: &[u8; 12], initial_counter: u32) -> Self {
        Self::from_cipher_with_counter(Aes128::new(key), nonce, initial_counter)
    }

    /// Create a new AES-128-CTR (32-bit counter) cipher from a pre-expanded
    /// [`Aes128`] block cipher, starting at counter `0`.
    pub fn from_cipher(cipher: Aes128, nonce: &[u8; 12]) -> Self {
        Self::from_cipher_with_counter(cipher, nonce, 0)
    }

    /// Create a new AES-128-CTR (32-bit counter) cipher from a pre-expanded
    /// [`Aes128`] block cipher, starting at `initial_counter`.
    pub fn from_cipher_with_counter(
        cipher: Aes128,
        nonce: &[u8; 12],
        initial_counter: u32,
    ) -> Self {
        Self {
            core: CtrCore::new(cipher, Counter32::new(nonce, initial_counter)),
        }
    }

    /// Seek the stream to a specific 16-byte block offset relative to the
    /// initial counter (wrapping within 32 bits).
    ///
    /// `seek(0)` resets the stream to the initial counter.
    pub fn seek(&mut self, block: u32) {
        self.core.seek(block);
    }

    /// Seek the stream to an arbitrary byte offset relative to the initial counter.
    ///
    /// `seek_bytes(0)` resets the stream to the initial counter, and
    /// `seek_bytes(u64::from(block) * 16)` is equivalent to [`seek(block)`](Self::seek).
    ///
    /// # Panics
    ///
    /// Panics if `byte_offset >= (1u64 << 36)` (64 GiB, the maximum span of a
    /// 32-bit block counter).
    pub fn seek_bytes(&mut self, byte_offset: u64) {
        self.core.seek_bytes(byte_offset);
    }

    /// Process `input` through the cipher, XORing with the keystream into `output`.
    ///
    /// To extract raw keystream bytes, pass an all-zero `input` slice.
    ///
    /// # Panics
    ///
    /// Panics if `input.len() != output.len()`.
    pub fn process(&mut self, input: &[u8], output: &mut [u8]) {
        self.core.process(input, output);
    }

    /// Process `data` in place, XORing with the keystream.
    ///
    /// To extract raw keystream bytes, pass an all-zero buffer.
    pub fn process_mut(&mut self, data: &mut [u8]) {
        self.core.process_mut(data);
    }
}

/// AES-256-CTR unauthenticated stream cipher with a 96-bit nonce and 32-bit
/// big-endian counter.
///
/// Counter blocks are formatted as `nonce (12 bytes) || counter (4 bytes, big-endian)`.
/// The 32-bit counter wraps within its 32 bits, leaving the 96-bit nonce untouched.
///
/// [`AesCtr256Be32::new`] initializes the counter to `0`. For protocols that
/// start at a non-zero counter (such as RFC 3686, which starts at `1`), use
/// [`AesCtr256Be32::new_with_counter`].
///
/// # Security Warning
///
/// AES-CTR is **unauthenticated** (confidentiality only). Never reuse a
/// `(key, nonce)` pair, and do not process more than 64 GiB (2^32 blocks) per
/// `(key, nonce)` pair, as the 32-bit counter will wrap and repeat keystream.
#[derive(Clone)]
pub struct AesCtr256Be32 {
    core: CtrCore<Aes256, Counter32>,
}

impl AesCtr256Be32 {
    /// Create a new AES-256-CTR (32-bit counter) cipher starting at counter `0`.
    pub fn new(key: &[u8; 32], nonce: &[u8; 12]) -> Self {
        Self::from_cipher_with_counter(Aes256::new(key), nonce, 0)
    }

    /// Create a new AES-256-CTR (32-bit counter) cipher starting at `initial_counter`.
    ///
    /// For RFC 3686, pass `initial_counter = 1`.
    pub fn new_with_counter(key: &[u8; 32], nonce: &[u8; 12], initial_counter: u32) -> Self {
        Self::from_cipher_with_counter(Aes256::new(key), nonce, initial_counter)
    }

    /// Create a new AES-256-CTR (32-bit counter) cipher from a pre-expanded
    /// [`Aes256`] block cipher, starting at counter `0`.
    pub fn from_cipher(cipher: Aes256, nonce: &[u8; 12]) -> Self {
        Self::from_cipher_with_counter(cipher, nonce, 0)
    }

    /// Create a new AES-256-CTR (32-bit counter) cipher from a pre-expanded
    /// [`Aes256`] block cipher, starting at `initial_counter`.
    pub fn from_cipher_with_counter(
        cipher: Aes256,
        nonce: &[u8; 12],
        initial_counter: u32,
    ) -> Self {
        Self {
            core: CtrCore::new(cipher, Counter32::new(nonce, initial_counter)),
        }
    }

    /// Seek the stream to a specific 16-byte block offset relative to the
    /// initial counter (wrapping within 32 bits).
    ///
    /// `seek(0)` resets the stream to the initial counter.
    pub fn seek(&mut self, block: u32) {
        self.core.seek(block);
    }

    /// Seek the stream to an arbitrary byte offset relative to the initial counter.
    ///
    /// `seek_bytes(0)` resets the stream to the initial counter, and
    /// `seek_bytes(u64::from(block) * 16)` is equivalent to [`seek(block)`](Self::seek).
    ///
    /// # Panics
    ///
    /// Panics if `byte_offset >= (1u64 << 36)` (64 GiB, the maximum span of a
    /// 32-bit block counter).
    pub fn seek_bytes(&mut self, byte_offset: u64) {
        self.core.seek_bytes(byte_offset);
    }

    /// Process `input` through the cipher, XORing with the keystream into `output`.
    ///
    /// To extract raw keystream bytes, pass an all-zero `input` slice.
    ///
    /// # Panics
    ///
    /// Panics if `input.len() != output.len()`.
    pub fn process(&mut self, input: &[u8], output: &mut [u8]) {
        self.core.process(input, output);
    }

    /// Process `data` in place, XORing with the keystream.
    ///
    /// To extract raw keystream bytes, pass an all-zero buffer.
    pub fn process_mut(&mut self, data: &mut [u8]) {
        self.core.process_mut(data);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    // ------------------------------------------------------------------
    // Official KATs: NIST SP 800-38A Appendix F.5 (128-bit BE counter)
    // ------------------------------------------------------------------

    // NIST SP 800-38A Appendix F.5.1 & F.5.2: CTR-AES128
    #[test]
    fn test_nist_sp800_38a_aes128_ctr() {
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let iv: [u8; 16] = [
            0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd,
            0xfe, 0xff,
        ];
        let plaintext: [u8; 64] = [
            0x6b, 0xc1, 0xbe, 0xe2, 0x2e, 0x40, 0x9f, 0x96, 0xe9, 0x3d, 0x7e, 0x11, 0x73, 0x93,
            0x17, 0x2a, 0xae, 0x2d, 0x8a, 0x57, 0x1e, 0x03, 0xac, 0x9c, 0x9e, 0xb7, 0x6f, 0xac,
            0x45, 0xaf, 0x8e, 0x51, 0x30, 0xc8, 0x1c, 0x46, 0xa3, 0x5c, 0xe4, 0x11, 0xe5, 0xfb,
            0xc1, 0x19, 0x1a, 0x0a, 0x52, 0xef, 0xf6, 0x9f, 0x24, 0x45, 0xdf, 0x4f, 0x9b, 0x17,
            0xad, 0x2b, 0x41, 0x7b, 0xe6, 0x6c, 0x37, 0x10,
        ];
        let expected_ct: [u8; 64] = [
            0x87, 0x4d, 0x61, 0x91, 0xb6, 0x20, 0xe3, 0x26, 0x1b, 0xef, 0x68, 0x64, 0x99, 0x0d,
            0xb6, 0xce, 0x98, 0x06, 0xf6, 0x6b, 0x79, 0x70, 0xfd, 0xff, 0x86, 0x17, 0x18, 0x7b,
            0xb9, 0xff, 0xfd, 0xff, 0x5a, 0xe4, 0xdf, 0x3e, 0xdb, 0xd5, 0xd3, 0x5e, 0x5b, 0x4f,
            0x09, 0x02, 0x0d, 0xb0, 0x3e, 0xab, 0x1e, 0x03, 0x1d, 0xda, 0x2f, 0xbe, 0x03, 0xd1,
            0x79, 0x21, 0x70, 0xa0, 0xf3, 0x00, 0x9c, 0xee,
        ];

        let mut ct = [0u8; 64];
        AesCtr128::new(&key, &iv).process(&plaintext, &mut ct);
        assert_eq!(ct, expected_ct);

        let mut pt = [0u8; 64];
        AesCtr128::new(&key, &iv).process(&ct, &mut pt);
        assert_eq!(pt, plaintext);

        // In-place round-trip
        let mut buf = plaintext;
        AesCtr128::new(&key, &iv).process_mut(&mut buf);
        assert_eq!(buf, expected_ct);
        AesCtr128::new(&key, &iv).process_mut(&mut buf);
        assert_eq!(buf, plaintext);
    }

    // NIST SP 800-38A Appendix F.5.5 & F.5.6: CTR-AES256
    #[test]
    fn test_nist_sp800_38a_aes256_ctr() {
        let key: [u8; 32] = [
            0x60, 0x3d, 0xeb, 0x10, 0x15, 0xca, 0x71, 0xbe, 0x2b, 0x73, 0xae, 0xf0, 0x85, 0x7d,
            0x77, 0x81, 0x1f, 0x35, 0x2c, 0x07, 0x3b, 0x61, 0x08, 0xd7, 0x2d, 0x98, 0x10, 0xa3,
            0x09, 0x14, 0xdf, 0xf4,
        ];
        let iv: [u8; 16] = [
            0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd,
            0xfe, 0xff,
        ];
        let plaintext: [u8; 64] = [
            0x6b, 0xc1, 0xbe, 0xe2, 0x2e, 0x40, 0x9f, 0x96, 0xe9, 0x3d, 0x7e, 0x11, 0x73, 0x93,
            0x17, 0x2a, 0xae, 0x2d, 0x8a, 0x57, 0x1e, 0x03, 0xac, 0x9c, 0x9e, 0xb7, 0x6f, 0xac,
            0x45, 0xaf, 0x8e, 0x51, 0x30, 0xc8, 0x1c, 0x46, 0xa3, 0x5c, 0xe4, 0x11, 0xe5, 0xfb,
            0xc1, 0x19, 0x1a, 0x0a, 0x52, 0xef, 0xf6, 0x9f, 0x24, 0x45, 0xdf, 0x4f, 0x9b, 0x17,
            0xad, 0x2b, 0x41, 0x7b, 0xe6, 0x6c, 0x37, 0x10,
        ];
        let expected_ct: [u8; 64] = [
            0x60, 0x1e, 0xc3, 0x13, 0x77, 0x57, 0x89, 0xa5, 0xb7, 0xa7, 0xf5, 0x04, 0xbb, 0xf3,
            0xd2, 0x28, 0xf4, 0x43, 0xe3, 0xca, 0x4d, 0x62, 0xb5, 0x9a, 0xca, 0x84, 0xe9, 0x90,
            0xca, 0xca, 0xf5, 0xc5, 0x2b, 0x09, 0x30, 0xda, 0xa2, 0x3d, 0xe9, 0x4c, 0xe8, 0x70,
            0x17, 0xba, 0x2d, 0x84, 0x98, 0x8d, 0xdf, 0xc9, 0xc5, 0x8d, 0xb6, 0x7a, 0xad, 0xa6,
            0x13, 0xc2, 0xdd, 0x08, 0x45, 0x79, 0x41, 0xa6,
        ];

        let mut ct = [0u8; 64];
        AesCtr256::new(&key, &iv).process(&plaintext, &mut ct);
        assert_eq!(ct, expected_ct);

        let mut pt = [0u8; 64];
        AesCtr256::new(&key, &iv).process(&ct, &mut pt);
        assert_eq!(pt, plaintext);

        let mut buf = plaintext;
        AesCtr256::new(&key, &iv).process_mut(&mut buf);
        assert_eq!(buf, expected_ct);
        AesCtr256::new(&key, &iv).process_mut(&mut buf);
        assert_eq!(buf, plaintext);
    }

    // ------------------------------------------------------------------
    // Official KATs: RFC 3686 Section 6 (96-bit nonce + 32-bit BE counter)
    // ------------------------------------------------------------------

    #[test]
    fn test_rfc3686_aes128_vectors() {
        // Test Vector #1: 16 bytes
        {
            let key: [u8; 16] = [
                0xae, 0x68, 0x52, 0xf8, 0x12, 0x10, 0x67, 0xcc, 0x4b, 0xf7, 0xa5, 0x76, 0x55, 0x77,
                0xf3, 0x9e,
            ];
            let nonce: [u8; 12] = [
                0x00, 0x00, 0x00, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            ];
            let pt = b"Single block msg";
            let expected: [u8; 16] = [
                0xe4, 0x09, 0x5d, 0x4f, 0xb7, 0xa7, 0xb3, 0x79, 0x2d, 0x61, 0x75, 0xa3, 0x26, 0x13,
                0x11, 0xb8,
            ];

            let mut ct = [0u8; 16];
            AesCtr128Be32::new_with_counter(&key, &nonce, 1).process(pt, &mut ct);
            assert_eq!(ct, expected);

            // Equivalent via new() + seek(1)
            let mut c = AesCtr128Be32::new(&key, &nonce);
            c.seek(1);
            let mut ct2 = [0u8; 16];
            c.process(pt, &mut ct2);
            assert_eq!(ct2, expected);
        }

        // Test Vector #2: 32 bytes
        {
            let key: [u8; 16] = [
                0x7e, 0x24, 0x06, 0x78, 0x17, 0xfa, 0xe0, 0xd7, 0x43, 0xd6, 0xce, 0x1f, 0x32, 0x53,
                0x91, 0x63,
            ];
            let nonce: [u8; 12] = [
                0x00, 0x6c, 0xb6, 0xdb, 0xc0, 0x54, 0x3b, 0x59, 0xda, 0x48, 0xd9, 0x0b,
            ];
            let pt: [u8; 32] = core::array::from_fn(|i| i as u8);
            let expected: [u8; 32] = [
                0x51, 0x04, 0xa1, 0x06, 0x16, 0x8a, 0x72, 0xd9, 0x79, 0x0d, 0x41, 0xee, 0x8e, 0xda,
                0xd3, 0x88, 0xeb, 0x2e, 0x1e, 0xfc, 0x46, 0xda, 0x57, 0xc8, 0xfc, 0xe6, 0x30, 0xdf,
                0x91, 0x41, 0xbe, 0x28,
            ];

            let mut ct = [0u8; 32];
            AesCtr128Be32::new_with_counter(&key, &nonce, 1).process(&pt, &mut ct);
            assert_eq!(ct, expected);
        }

        // Test Vector #3: 36 bytes (non-block-aligned)
        {
            let key: [u8; 16] = [
                0x76, 0x91, 0xbe, 0x03, 0x5e, 0x50, 0x20, 0xa8, 0xac, 0x6e, 0x61, 0x85, 0x29, 0xf9,
                0xa0, 0xdc,
            ];
            let nonce: [u8; 12] = [
                0x00, 0xe0, 0x01, 0x7b, 0x27, 0x77, 0x7f, 0x3f, 0x4a, 0x17, 0x86, 0xf0,
            ];
            let pt: [u8; 36] = core::array::from_fn(|i| i as u8);
            let expected: [u8; 36] = [
                0xc1, 0xcf, 0x48, 0xa8, 0x9f, 0x2f, 0xfd, 0xd9, 0xcf, 0x46, 0x52, 0xe9, 0xef, 0xdb,
                0x72, 0xd7, 0x45, 0x40, 0xa4, 0x2b, 0xde, 0x6d, 0x78, 0x36, 0xd5, 0x9a, 0x5c, 0xea,
                0xae, 0xf3, 0x10, 0x53, 0x25, 0xb2, 0x07, 0x2f,
            ];

            let mut ct = [0u8; 36];
            AesCtr128Be32::new_with_counter(&key, &nonce, 1).process(&pt, &mut ct);
            assert_eq!(ct, expected);
        }
    }

    #[test]
    fn test_rfc3686_aes256_vectors() {
        // Test Vector #7: 16 bytes
        {
            let key: [u8; 32] = [
                0x77, 0x6b, 0xef, 0xf2, 0x85, 0x1d, 0xb0, 0x6f, 0x4c, 0x8a, 0x05, 0x42, 0xc8, 0x69,
                0x6f, 0x6c, 0x6a, 0x81, 0xaf, 0x1e, 0xec, 0x96, 0xb4, 0xd3, 0x7f, 0xc1, 0xd6, 0x89,
                0xe6, 0xc1, 0xc1, 0x04,
            ];
            let nonce: [u8; 12] = [
                0x00, 0x00, 0x00, 0x60, 0xdb, 0x56, 0x72, 0xc9, 0x7a, 0xa8, 0xf0, 0xb2,
            ];
            let pt = b"Single block msg";
            let expected: [u8; 16] = [
                0x14, 0x5a, 0xd0, 0x1d, 0xbf, 0x82, 0x4e, 0xc7, 0x56, 0x08, 0x63, 0xdc, 0x71, 0xe3,
                0xe0, 0xc0,
            ];

            let mut ct = [0u8; 16];
            AesCtr256Be32::new_with_counter(&key, &nonce, 1).process(pt, &mut ct);
            assert_eq!(ct, expected);
        }

        // Test Vector #8: 32 bytes
        {
            let key: [u8; 32] = [
                0xf6, 0xd6, 0x6d, 0x6b, 0xd5, 0x2d, 0x59, 0xbb, 0x07, 0x96, 0x36, 0x58, 0x79, 0xef,
                0xf8, 0x86, 0xc6, 0x6d, 0xd5, 0x1a, 0x5b, 0x6a, 0x99, 0x74, 0x4b, 0x50, 0x59, 0x0c,
                0x87, 0xa2, 0x38, 0x84,
            ];
            let nonce: [u8; 12] = [
                0x00, 0xfa, 0xac, 0x24, 0xc1, 0x58, 0x5e, 0xf1, 0x5a, 0x43, 0xd8, 0x75,
            ];
            let pt: [u8; 32] = core::array::from_fn(|i| i as u8);
            let expected: [u8; 32] = [
                0xf0, 0x5e, 0x23, 0x1b, 0x38, 0x94, 0x61, 0x2c, 0x49, 0xee, 0x00, 0x0b, 0x80, 0x4e,
                0xb2, 0xa9, 0xb8, 0x30, 0x6b, 0x50, 0x8f, 0x83, 0x9d, 0x6a, 0x55, 0x30, 0x83, 0x1d,
                0x93, 0x44, 0xaf, 0x1c,
            ];

            let mut ct = [0u8; 32];
            AesCtr256Be32::new_with_counter(&key, &nonce, 1).process(&pt, &mut ct);
            assert_eq!(ct, expected);
        }

        // Test Vector #9: 36 bytes (non-block-aligned)
        {
            let key: [u8; 32] = [
                0xff, 0x7a, 0x61, 0x7c, 0xe6, 0x91, 0x48, 0xe4, 0xf1, 0x72, 0x6e, 0x2f, 0x43, 0x58,
                0x1d, 0xe2, 0xaa, 0x62, 0xd9, 0xf8, 0x05, 0x53, 0x2e, 0xdf, 0xf1, 0xee, 0xd6, 0x87,
                0xfb, 0x54, 0x15, 0x3d,
            ];
            let nonce: [u8; 12] = [
                0x00, 0x1c, 0xc5, 0xb7, 0x51, 0xa5, 0x1d, 0x70, 0xa1, 0xc1, 0x11, 0x48,
            ];
            let pt: [u8; 36] = core::array::from_fn(|i| i as u8);
            let expected: [u8; 36] = [
                0xeb, 0x6c, 0x52, 0x82, 0x1d, 0x0b, 0xbb, 0xf7, 0xce, 0x75, 0x94, 0x46, 0x2a, 0xca,
                0x4f, 0xaa, 0xb4, 0x07, 0xdf, 0x86, 0x65, 0x69, 0xfd, 0x07, 0xf4, 0x8c, 0xc0, 0xb5,
                0x83, 0xd6, 0x07, 0x1f, 0x1e, 0xc0, 0xe6, 0xb8,
            ];

            let mut ct = [0u8; 36];
            AesCtr256Be32::new_with_counter(&key, &nonce, 1).process(&pt, &mut ct);
            assert_eq!(ct, expected);
        }
    }

    // ------------------------------------------------------------------
    // Counter increment & wraparound semantics
    // ------------------------------------------------------------------

    /// Identity cipher: makes the raw counter block sequence directly observable.
    #[derive(Clone)]
    struct Identity;

    impl BlockEncryptor for Identity {
        fn encrypt_block(&self, block: &[u8; BLOCK_BYTES]) -> [u8; BLOCK_BYTES] {
            *block
        }

        fn encrypt_blocks(
            &self,
            blocks: &[[u8; BLOCK_BYTES]; PARALLEL_BLOCKS],
        ) -> [[u8; BLOCK_BYTES]; PARALLEL_BLOCKS] {
            *blocks
        }
    }

    fn counter128_blocks(iv: &[u8; 16], nblocks: usize) -> Vec<[u8; BLOCK_BYTES]> {
        let mut out = vec![0u8; nblocks * BLOCK_BYTES];
        CtrCore::new(Identity, Counter128::new(iv)).process_mut(&mut out);
        out.as_chunks::<BLOCK_BYTES>().0.to_vec()
    }

    fn counter32_blocks(nonce: &[u8; 12], initial: u32, nblocks: usize) -> Vec<[u8; BLOCK_BYTES]> {
        let mut out = vec![0u8; nblocks * BLOCK_BYTES];
        CtrCore::new(Identity, Counter32::new(nonce, initial)).process_mut(&mut out);
        out.as_chunks::<BLOCK_BYTES>().0.to_vec()
    }

    #[test]
    fn test_counter128_carry_and_wraparound() {
        // Carry across the 32-bit boundary into byte 11 (distinguishes BE128 from BE32)
        let iv_carry32 = [
            0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xff, 0xff,
            0xff, 0xff,
        ];
        let blocks = counter128_blocks(&iv_carry32, 2);
        assert_eq!(blocks[0], iv_carry32);
        assert_eq!(
            blocks[1],
            [
                0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xab, 0x00, 0x00,
                0x00, 0x00
            ]
        );

        // Full 128-bit wraparound at every offset within a PARALLEL_BLOCKS group
        for offset in 0..(2 * PARALLEL_BLOCKS as u128) {
            let start = 0u128.wrapping_sub(offset);
            let blocks = counter128_blocks(&start.to_be_bytes(), 3 * PARALLEL_BLOCKS);
            for (i, block) in blocks.iter().enumerate() {
                assert_eq!(
                    *block,
                    start.wrapping_add(i as u128).to_be_bytes(),
                    "128-bit wrap mismatch at block {i} starting from {start:#x}"
                );
            }
        }
    }

    #[test]
    fn test_aes128_ctr_128bit_wraparound_kat() {
        // Cross-checked against OpenSSL `aes-128-ctr` with iv = 0xff..fffe
        let key: [u8; 16] = core::array::from_fn(|i| i as u8);
        let iv: [u8; 16] = [
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xfe,
        ];
        let expected: [u8; 48] = [
            0xb6, 0xb5, 0xc2, 0xd8, 0x2d, 0x8b, 0xd4, 0x0f, 0xcf, 0x4e, 0xd8, 0xf4, 0xae, 0x6e,
            0x97, 0xee, 0x3c, 0x44, 0x1f, 0x32, 0xce, 0x07, 0x82, 0x23, 0x64, 0xd7, 0xa2, 0x99,
            0x0e, 0x50, 0xbb, 0x13, 0xc6, 0xa1, 0x3b, 0x37, 0x87, 0x8f, 0x5b, 0x82, 0x6f, 0x4f,
            0x81, 0x62, 0xa1, 0xc8, 0xd8, 0x79,
        ];

        let mut ks = [0u8; 48];
        AesCtr128::new(&key, &iv).process_mut(&mut ks);
        assert_eq!(ks, expected);
    }

    #[test]
    fn test_counter32_wraps_within_32_bits() {
        let nonce = [0xaa; 12];
        for offset in 0..(2 * PARALLEL_BLOCKS as u32) {
            let start = 0u32.wrapping_sub(offset);
            let blocks = counter32_blocks(&nonce, start, 3 * PARALLEL_BLOCKS);
            for (i, block) in blocks.iter().enumerate() {
                let mut expected = [0u8; 16];
                expected[..12].copy_from_slice(&nonce);
                expected[12..].copy_from_slice(&start.wrapping_add(i as u32).to_be_bytes());
                assert_eq!(
                    *block, expected,
                    "32-bit wrap mismatch at block {i} starting from {start:#x}"
                );
            }
        }
    }

    // ------------------------------------------------------------------
    // Chunking, bulk fast path, process vs process_mut, from_cipher
    // ------------------------------------------------------------------

    #[test]
    fn test_chunking_and_from_cipher_all_variants() {
        let key128: [u8; 16] = core::array::from_fn(|i| (i as u8).wrapping_mul(17) ^ 0x3c);
        let key256: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(29) ^ 0x5a);
        let iv: [u8; 16] = core::array::from_fn(|i| 0xf0u8.wrapping_add(i as u8));
        let nonce: [u8; 12] = core::array::from_fn(|i| 0xa0u8.wrapping_add(i as u8));
        let input: [u8; 293] = core::array::from_fn(|i| ((i * 11 + 5) & 0xff) as u8);
        let chunk_sizes = [1, 3, 7, 15, 16, 17, 31, 33, 63, 64, 65, 127, 128, 129, 292];

        // AesCtr128
        {
            let mut expected = [0u8; 293];
            AesCtr128::new(&key128, &iv).process(&input, &mut expected);

            let mut via_from = input;
            AesCtr128::from_cipher(Aes128::new(&key128), &iv).process_mut(&mut via_from);
            assert_eq!(via_from, expected);

            for chunk in chunk_sizes {
                let mut c1 = AesCtr128::new(&key128, &iv);
                let mut got1 = [0u8; 293];
                for (inp, out) in input.chunks(chunk).zip(got1.chunks_mut(chunk)) {
                    c1.process(inp, out);
                }
                assert_eq!(got1, expected, "AesCtr128 process chunk={chunk}");

                let mut c2 = AesCtr128::new(&key128, &iv);
                let mut got2 = input;
                for blk in got2.chunks_mut(chunk) {
                    c2.process_mut(blk);
                }
                assert_eq!(got2, expected, "AesCtr128 process_mut chunk={chunk}");
            }
        }

        // AesCtr256
        {
            let mut expected = [0u8; 293];
            AesCtr256::new(&key256, &iv).process(&input, &mut expected);

            let mut via_from = input;
            AesCtr256::from_cipher(Aes256::new(&key256), &iv).process_mut(&mut via_from);
            assert_eq!(via_from, expected);

            for chunk in chunk_sizes {
                let mut c1 = AesCtr256::new(&key256, &iv);
                let mut got1 = [0u8; 293];
                for (inp, out) in input.chunks(chunk).zip(got1.chunks_mut(chunk)) {
                    c1.process(inp, out);
                }
                assert_eq!(got1, expected, "AesCtr256 process chunk={chunk}");

                let mut c2 = AesCtr256::new(&key256, &iv);
                let mut got2 = input;
                for blk in got2.chunks_mut(chunk) {
                    c2.process_mut(blk);
                }
                assert_eq!(got2, expected, "AesCtr256 process_mut chunk={chunk}");
            }
        }

        // AesCtr128Be32
        {
            let mut expected = [0u8; 293];
            AesCtr128Be32::new_with_counter(&key128, &nonce, 7).process(&input, &mut expected);

            let mut via_from = input;
            AesCtr128Be32::from_cipher_with_counter(Aes128::new(&key128), &nonce, 7)
                .process_mut(&mut via_from);
            assert_eq!(via_from, expected);

            // from_cipher starts at counter 0
            let mut zero_new = [0u8; 293];
            let mut zero_from = [0u8; 293];
            AesCtr128Be32::new(&key128, &nonce).process(&input, &mut zero_new);
            AesCtr128Be32::from_cipher(Aes128::new(&key128), &nonce)
                .process(&input, &mut zero_from);
            assert_eq!(zero_new, zero_from);

            for chunk in chunk_sizes {
                let mut c = AesCtr128Be32::new_with_counter(&key128, &nonce, 7);
                let mut got = [0u8; 293];
                for (inp, out) in input.chunks(chunk).zip(got.chunks_mut(chunk)) {
                    c.process(inp, out);
                }
                assert_eq!(got, expected, "AesCtr128Be32 process chunk={chunk}");
            }
        }

        // AesCtr256Be32
        {
            let mut expected = [0u8; 293];
            AesCtr256Be32::new_with_counter(&key256, &nonce, 42).process(&input, &mut expected);

            let mut via_from = input;
            AesCtr256Be32::from_cipher_with_counter(Aes256::new(&key256), &nonce, 42)
                .process_mut(&mut via_from);
            assert_eq!(via_from, expected);

            let mut zero_new = [0u8; 293];
            let mut zero_from = [0u8; 293];
            AesCtr256Be32::new(&key256, &nonce).process(&input, &mut zero_new);
            AesCtr256Be32::from_cipher(Aes256::new(&key256), &nonce)
                .process(&input, &mut zero_from);
            assert_eq!(zero_new, zero_from);

            for chunk in chunk_sizes {
                let mut c = AesCtr256Be32::new_with_counter(&key256, &nonce, 42);
                let mut got = [0u8; 293];
                for (inp, out) in input.chunks(chunk).zip(got.chunks_mut(chunk)) {
                    c.process(inp, out);
                }
                assert_eq!(got, expected, "AesCtr256Be32 process chunk={chunk}");
            }
        }
    }

    // ------------------------------------------------------------------
    // Block-level and byte-level seeking
    // ------------------------------------------------------------------

    #[test]
    fn test_seek_and_seek_bytes_128() {
        let key: [u8; 16] = core::array::from_fn(|i| (i as u8).wrapping_mul(13));
        let iv: [u8; 16] = [
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xfd,
        ];

        // Generate a 320-byte reference keystream (20 blocks, crossing 128-bit wraparound).
        let mut full_ks = [0u8; 320];
        AesCtr128::new(&key, &iv).process_mut(&mut full_ks);

        let mut cipher = AesCtr128::new(&key, &iv);

        // Block-level seek: forward, backward, to zero, and across wraparound
        for block in [0usize, 1, 2, 3, 7, 15, 19, 4, 0] {
            cipher.seek(block as u64);
            let mut out = [0u8; 32];
            let avail = core::cmp::min(out.len(), full_ks.len() - block * 16);
            cipher.process_mut(&mut out[..avail]);
            assert_eq!(
                &out[..avail],
                &full_ks[block * 16..block * 16 + avail],
                "block seek mismatch at block={block}"
            );
        }

        // Byte-level seek: block-aligned, mid-block, backward within same block, across wrap
        for &offset in &[
            0usize, 1, 5, 15, 16, 17, 31, 32, 33, 47, 48, 49, 127, 128, 129, 255, 290, 319, 3, 0,
        ] {
            cipher.seek_bytes(offset as u64);
            // Process in two pieces (small + larger) to exercise buffered tail -> bulk path
            let remaining = full_ks.len() - offset;
            let mut out = vec![0u8; remaining];
            let split = core::cmp::min(5, remaining);
            cipher.process_mut(&mut out[..split]);
            cipher.process_mut(&mut out[split..]);
            assert_eq!(
                &out[..],
                &full_ks[offset..],
                "byte seek mismatch at offset={offset}"
            );
        }
    }

    #[test]
    fn test_seek_and_seek_bytes_256() {
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(7) ^ 0xa5);
        let iv: [u8; 16] = core::array::from_fn(|i| i as u8);

        let mut full_ks = [0u8; 300];
        AesCtr256::new(&key, &iv).process_mut(&mut full_ks);

        let mut cipher = AesCtr256::new(&key, &iv);
        for &offset in &[0usize, 1, 15, 16, 17, 135, 200, 299, 0] {
            cipher.seek_bytes(offset as u64);
            let mut out = vec![0u8; full_ks.len() - offset];
            cipher.process_mut(&mut out);
            assert_eq!(&out[..], &full_ks[offset..]);
        }

        cipher.seek(5);
        let mut out = [0u8; 64];
        cipher.process_mut(&mut out);
        assert_eq!(&out[..], &full_ks[80..144]);
    }

    #[test]
    fn test_seek_and_seek_bytes_be32() {
        let key128: [u8; 16] = core::array::from_fn(|i| (i as u8).wrapping_mul(19));
        let key256: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(23));
        let nonce: [u8; 12] = [0x12; 12];

        // Start near u32::MAX so seeking and streaming cross the 32-bit wrap boundary.
        let initial = u32::MAX - 2;

        // AesCtr128Be32
        {
            let mut full_ks = [0u8; 300];
            AesCtr128Be32::new_with_counter(&key128, &nonce, initial).process_mut(&mut full_ks);

            let mut cipher = AesCtr128Be32::new_with_counter(&key128, &nonce, initial);
            for &offset in &[0usize, 1, 15, 16, 47, 48, 49, 130, 299, 2, 0] {
                cipher.seek_bytes(offset as u64);
                let mut out = vec![0u8; full_ks.len() - offset];
                cipher.process_mut(&mut out);
                assert_eq!(&out[..], &full_ks[offset..], "Be32-128 offset={offset}");
            }

            cipher.seek(3);
            let mut out = [0u8; 48];
            cipher.process_mut(&mut out);
            assert_eq!(&out[..], &full_ks[48..96]);
        }

        // AesCtr256Be32
        {
            let mut full_ks = [0u8; 300];
            AesCtr256Be32::new_with_counter(&key256, &nonce, initial).process_mut(&mut full_ks);

            let mut cipher = AesCtr256Be32::new_with_counter(&key256, &nonce, initial);
            for &offset in &[0usize, 1, 15, 16, 47, 48, 49, 130, 299, 2, 0] {
                cipher.seek_bytes(offset as u64);
                let mut out = vec![0u8; full_ks.len() - offset];
                cipher.process_mut(&mut out);
                assert_eq!(&out[..], &full_ks[offset..], "Be32-256 offset={offset}");
            }

            cipher.seek(3);
            let mut out = [0u8; 48];
            cipher.process_mut(&mut out);
            assert_eq!(&out[..], &full_ks[48..96]);
        }
    }

    #[test]
    fn test_seek_bytes_be32_max_valid_offset() {
        let key = [0x42u8; 16];
        let nonce = [0x24u8; 12];
        let max_valid = MAX_BE32_BYTES - 1; // block u32::MAX, byte 15

        let mut c1 = AesCtr128Be32::new(&key, &nonce);
        c1.seek_bytes(max_valid);
        let mut b1 = [0u8; 1];
        c1.process_mut(&mut b1);

        let mut c2 = AesCtr128Be32::new(&key, &nonce);
        c2.seek(u32::MAX);
        let mut block = [0u8; 16];
        c2.process_mut(&mut block);

        assert_eq!(b1[0], block[15]);
    }

    #[test]
    #[should_panic(expected = "exceeds 32-bit counter range")]
    fn test_seek_bytes_be32_128_out_of_range_panics() {
        let mut c = AesCtr128Be32::new(&[0u8; 16], &[0u8; 12]);
        c.seek_bytes(MAX_BE32_BYTES);
    }

    #[test]
    #[should_panic(expected = "exceeds 32-bit counter range")]
    fn test_seek_bytes_be32_256_out_of_range_panics() {
        let mut c = AesCtr256Be32::new(&[0u8; 32], &[0u8; 12]);
        c.seek_bytes(MAX_BE32_BYTES);
    }

    #[test]
    #[should_panic(expected = "same size")]
    fn test_process_mismatched_lengths_panics() {
        let mut c = AesCtr128::new(&[0u8; 16], &[0u8; 16]);
        let mut out = [0u8; 15];
        c.process(&[0u8; 16], &mut out);
    }

    #[test]
    fn test_empty_input_is_noop() {
        let key = [0x11u8; 16];
        let iv = [0x22u8; 16];
        let mut expected = [0u8; 32];
        AesCtr128::new(&key, &iv).process_mut(&mut expected);

        let mut c = AesCtr128::new(&key, &iv);
        let mut got = [0u8; 32];
        c.process(&[], &mut []);
        c.process_mut(&mut []);
        c.process_mut(&mut got[..5]);
        // Empty calls mid-block must not disturb buffered keystream
        c.process(&[], &mut []);
        c.process_mut(&mut []);
        c.process_mut(&mut got[5..]);
        assert_eq!(got, expected);
    }

    // ------------------------------------------------------------------
    // Cross-check against AES-GCM keystream (96-bit nonce, counter = 2)
    // ------------------------------------------------------------------

    #[cfg(feature = "aes-gcm")]
    #[test]
    fn test_be32_matches_aes_gcm_keystream() {
        use crate::aes_gcm::{AesGcm128, AesGcm256, Tag};

        let key128: [u8; 16] = core::array::from_fn(|i| i as u8);
        let key256: [u8; 32] = core::array::from_fn(|i| i as u8);
        let nonce: [u8; 12] = core::array::from_fn(|i| 0x10 + i as u8);

        for &len in &[0usize, 1, 15, 16, 17, 64, 128, 129, 300] {
            let pt: Vec<u8> = (0..len).map(|i| (i * 37 + 1) as u8).collect();

            // AES-128: GCM CTR starts at inc32(nonce || 0x00000001) = 2
            let mut gcm_ct = vec![0u8; len];
            let mut tag = Tag([0u8; 16]);
            AesGcm128::new(&key128).encrypt(&nonce, b"aad", &pt, &mut gcm_ct, &mut tag);

            let mut ctr_ct = vec![0u8; len];
            AesCtr128Be32::new_with_counter(&key128, &nonce, 2).process(&pt, &mut ctr_ct);
            assert_eq!(ctr_ct, gcm_ct, "AES-128 GCM/CTR mismatch at len={len}");

            // AES-256
            let mut gcm_ct = vec![0u8; len];
            let mut tag = Tag([0u8; 16]);
            AesGcm256::new(&key256).encrypt(&nonce, b"aad", &pt, &mut gcm_ct, &mut tag);

            let mut ctr_ct = vec![0u8; len];
            AesCtr256Be32::new_with_counter(&key256, &nonce, 2).process(&pt, &mut ctr_ct);
            assert_eq!(ctr_ct, gcm_ct, "AES-256 GCM/CTR mismatch at len={len}");
        }
    }
}

#[cfg(all(test, feature = "with-bench"))]
mod bench {
    use super::*;
    use ::test::Bencher;

    #[bench]
    pub fn aes128_ctr_1k(bh: &mut Bencher) {
        let mut cipher = AesCtr128::new(&[1u8; 16], &[2u8; 16]);
        let mut buf = [3u8; 1024];
        bh.iter(|| cipher.process_mut(&mut buf));
        bh.bytes = buf.len() as u64;
    }

    #[bench]
    pub fn aes128_ctr_64k(bh: &mut Bencher) {
        let mut cipher = AesCtr128::new(&[1u8; 16], &[2u8; 16]);
        let mut buf = [3u8; 65536];
        bh.iter(|| cipher.process_mut(&mut buf));
        bh.bytes = buf.len() as u64;
    }

    #[bench]
    pub fn aes256_ctr_1k(bh: &mut Bencher) {
        let mut cipher = AesCtr256::new(&[1u8; 32], &[2u8; 16]);
        let mut buf = [3u8; 1024];
        bh.iter(|| cipher.process_mut(&mut buf));
        bh.bytes = buf.len() as u64;
    }

    #[bench]
    pub fn aes256_ctr_64k(bh: &mut Bencher) {
        let mut cipher = AesCtr256::new(&[1u8; 32], &[2u8; 16]);
        let mut buf = [3u8; 65536];
        bh.iter(|| cipher.process_mut(&mut buf));
        bh.bytes = buf.len() as u64;
    }
}
