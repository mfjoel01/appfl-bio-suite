// A minimal WebAssembly module, assembled by hand so the browser demo needs no toolchain.
// It stands in for the platform's Wasm trainer: the page copies weights into its memory, the
// kernel changes every float32 in place, and the page copies them back out. The copies are
// what the hello world measures. The kernel is not training.
//
// (module
//   (memory (export "memory") 1)
//   (func (export "nudge") (param $ptr i32) (param $n i32) (param $d f32)
//     (local $i i32) (local $a i32)
//     (block (loop
//       (br_if 1 (i32.ge_u (local.get $i) (local.get $n)))
//       (f32.store (local.tee $a (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2))))
//                  (f32.add (f32.load (local.get $a)) (local.get $d)))
//       (local.set $i (i32.add (local.get $i) (i32.const 1)))
//       (br 0)))))
export const NUDGE_WASM = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, //           magic, version 1
  0x01, 0x07, 0x01, 0x60, 0x03, 0x7f, 0x7f, 0x7d, 0x00, //     type: (i32, i32, f32) -> ()
  0x03, 0x02, 0x01, 0x00, //                                   function 0 has type 0
  0x05, 0x03, 0x01, 0x00, 0x01, //                             memory: min 1 page
  0x07, 0x12, 0x02, //                                         exports, 2 of them
  0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x00, //     "memory" -> memory 0
  0x05, 0x6e, 0x75, 0x64, 0x67, 0x65, 0x00, 0x00, //           "nudge" -> function 0
  0x0a, 0x31, 0x01, 0x2f, //                                   code: 1 body, 47 bytes
  0x01, 0x02, 0x7f, //                                         2 locals of i32: $i, $a
  0x02, 0x40, 0x03, 0x40, //                                   block, loop
  0x20, 0x03, 0x20, 0x01, 0x4f, 0x0d, 0x01, //                 br_if 1 (i >= n)
  0x20, 0x00, 0x20, 0x03, 0x41, 0x02, 0x74, 0x6a, //           ptr + (i << 2)
  0x22, 0x04, 0x20, 0x04, 0x2a, 0x02, 0x00, //                 a = that; f32.load a
  0x20, 0x02, 0x92, 0x38, 0x02, 0x00, //                       + d; f32.store a
  0x20, 0x03, 0x41, 0x01, 0x6a, 0x21, 0x03, //                 i = i + 1
  0x0c, 0x00, 0x0b, 0x0b, 0x0b, //                             br 0; end loop, block, func
]);

/** Instantiate the module. Returns its memory and the nudge kernel. */
export async function instantiateNudge() {
  const { instance } = await WebAssembly.instantiate(NUDGE_WASM);
  return { memory: instance.exports.memory, nudge: instance.exports.nudge };
}
