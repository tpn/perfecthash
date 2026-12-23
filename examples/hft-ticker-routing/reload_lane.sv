// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// One bipartite leg. The controls are invariant while any key is in flight.
// Hash ordinals in order: MultiplyShiftR, MultiplyShiftRX, Mulshrolate2RX,
// Mulshrolate4RX, XorShiftMultiplyRX, MultiplyXorShiftMultiplyRX.
module reload_lane (
    input logic clk,
    input logic [31:0] projected, seed, extra, elements, bank_mask,
    input logic [4:0] shift_r, shift_rx, rotation,
    input logic [2:0] hash_id,
    input logic fast_range,
    output logic [15:0] addr
);
    logic [31:0] pre, shifted, d1, d2, x1, y1, product;
    logic [31:0] mid, mixed, p1, p2, x2, y2, u;
    logic [31:0] final_shift, reduced, x3, y3;
    logic [15:0] vertex;
    logic [15:0] masked [0:6];

    // FastRange MultiplyShiftR rotates before range reduction. Its And
    // counterpart shifts without wrapping. All RX And hashes use byte 1.
    wire [4:0] rot = hash_id == 0 ? shift_r : rotation;
    wire [4:0] amount = fast_range ? 0 : (hash_id == 0 ? shift_r : shift_rx);

    reload_mul first_product(clk, x1, y1, product);
    reload_mul second_product(clk, x2, y2, u);
    reload_mul #(.HIGH(1), .OUT_BITS(16)) range_product(clk, x3, y3, vertex);

    always_ff @(posedge clk) begin
        // Edges 4-6. Pre-multiply xor for XorShiftMultiplyRX only.
        pre <= projected >> rotation[1:0];
        d1 <= projected;
        shifted <= pre >> {rotation[4:2], 2'b00};
        d2 <= d1;
        x1 <= hash_id == 4 ? d2 ^ shifted : d2;
        y1 <= seed;

        // Edges 13-15. Split the barrel shifter in two. A zero high
        // word on both stages selects a logical shift instead of a rotate.
        mid <= 32'({hash_id == 5 ? 32'b0 : product, product} >> rot[1:0]);
        p1 <= product;
        mixed <= 32'({hash_id == 5 ? 32'b0 : mid, mid} >> {rot[4:2], 2'b00});
        p2 <= p1;
        case (hash_id)
            0: x2 <= fast_range ? mixed : p2;
            2, 3: x2 <= mixed;
            5: x2 <= p2 ^ mixed;
            default: x2 <= p2;
        endcase
        y2 <= hash_id == 3 || hash_id == 5 ? extra : 32'd1;

        // Edges 22-30. Both paths reach the bank address at the same edge.
        final_shift <= u >> amount[1:0];
        reduced <= final_shift >> {amount[4:2], 2'b00};
        x3 <= reduced;
        y3 <= elements;
        masked[0] <= 16'(reduced & bank_mask);
        for (integer i = 1; i <= 6; i++) masked[i] <= masked[i-1];

        // Edge 31. Both banks are addressed locally, starting at zero.
        addr <= fast_range ? vertex : masked[6];
    end
endmodule
