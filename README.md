# LightBench

LightBench inspects the original images of slit decks and output screens on a small optical bench. Its survey retains detector photos, independently supplied acquisition masks, and saved findings.

Open sample L-8 or import detector frames with the same scale and orientation. **Optical slit ledger** records four native slit card rows, the chosen interchangeable middle seat, the sampled columns, and the native readout locations on the screen. **Screen shutter check** uses the live lamp-on capture, the independently acquired lamp-off capture under the same setup, and optionally a saved slit ledger to restore the measured scope and marked points. It lists both original measured values and their support. **Native screen row** reads the original points directly. The screen coating tools inspect stock uniformity separately.

L-8 is procedural. The ordinary tools report openings and screen values for inspection and do not certify the optical routes or a user's delivery purpose. Run docker compose and open http://127.0.0.1:8271/.
