// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// CompactPilot for the 1.5M option directory. The dimensions are fixed,
// the seed, pilots, overflow entries and verification tags are reloadable.
// Quiesce the source, wait for idle, then reset both router and verifier
// before replacing any table, including the external book records.
module pilot_router #(
    parameter integer TAG_BITS = 8
) (
    input logic clk, reset,
    input logic load_valid, load_last,
    input logic [63:0] load_data,
    input logic [31:0] load_epoch,
    output logic load_ready, load_error, active, idle,
    output logic [4:0] tag_width,

    input logic in_valid,
    output logic in_ready,
    input logic [63:0] key_in,

    // Diagnostic only. A matching fingerprint is never an exact hit.
    output logic candidate_valid, candidate_verify, candidate_overflow,
    output logic [20:0] candidate_slot,

    // Ordered read requests. An adapter can fetch one 128-bit beat at
    // base[epoch] + 16*slot. It must preserve both order and identity.
    output logic req_valid,
    input logic req_ready,
    output logic [31:0] req_epoch, req_id,
    output logic [20:0] req_slot,
    input logic rsp_valid, rsp_error,
    output logic rsp_ready,
    input logic [31:0] rsp_epoch, rsp_id, rsp_book,
    input logic [63:0] rsp_key,

    output logic out_valid, out_hit, out_error, protocol_error,
    input logic out_ready,
    output logic [20:0] out_slot,
    output logic [31:0] out_book, out_id
);
    localparam integer N = 1500000;
    localparam integer PARTS = 15;
    localparam integer B = 27473;
    localparam integer S = 101440;
    localparam integer PILOTS = PARTS * B;
    localparam integer REMAPS = PARTS * S - N;
    localparam integer TAG_LOCAL = TAG_BITS == 8 ? 14 : 13;
    localparam logic [63:0] K1 = 64'hbf58476d1ce4e5b9;
    localparam logic [63:0] K2 = 64'h94d049bb133111eb;

    // Ordered image stream, one zero-extended word per transfer. A
    // complete image includes the final physical write before admission.
    localparam logic [2:0] SEED = 0, PILOT = 1, REMAP = 2, TAG = 3, ARM = 4;
    logic [2:0] phase;
    logic [20:0] position, write_addr;
    logic [20:0] write_data;
    logic wr_pilot, wr_remap, wr_tag;
    logic [63:0] seed;
    logic [31:0] epoch;
    assign tag_width = 5'(TAG_BITS);
    assign load_ready = !reset && !load_error && phase != ARM;
    wire final_word = phase == TAG && position == 21'(N-1);
    wire bad_word = (load_last != final_word) ||
                    (phase == PILOT && |load_data[63:8]) ||
                    (phase == REMAP && load_data >= 64'(N)) ||
                    (phase == TAG && |load_data[63:TAG_BITS]);

    always_ff @(posedge clk) begin
        wr_pilot <= 0;
        wr_remap <= 0;
        wr_tag <= 0;
        if (reset) begin
            active <= 0;
            load_error <= 0;
            phase <= SEED;
            position <= 0;
        end else if (load_ready && load_valid) begin
            if (bad_word) begin
                load_error <= 1;
            end else begin
                write_addr <= position;
                write_data <= load_data[20:0];
                wr_pilot <= phase == PILOT;
                wr_remap <= phase == REMAP;
                wr_tag <= phase == TAG;
                if (phase == SEED) begin
                    seed <= load_data;
                    epoch <= load_epoch;
                end
                if (phase == SEED ||
                    (phase == PILOT && position == 21'(PILOTS-1)) ||
                    (phase == REMAP && position == 21'(REMAPS-1)) ||
                    final_word) begin
                    position <= 0;
                    phase <= phase + 1'b1;
                end else position <= position + 1'b1;
            end
        end else if (phase == ARM) active <= 1;
    end

    // Edge 0 accepts one input and reserves storage until out_ready.
    // Delay valid along with each arithmetic stage. No stalled sink can
    // stop the fixed-latency path or overwrite a live reservation.
    logic [8:0] pending;
    logic [89:0] valid;
    logic [63:0] key, seeded, a, b, c, d, x;
    logic [63:0] unused_b_hi, unused_d_hi;
    wire take = in_ready && in_valid;
    assign in_ready = active && !reset && !protocol_error && pending < 256;
    assign idle = active && !reset && pending == 0;

    always_ff @(posedge clk) begin
        valid <= reset ? '0 : {valid[88:0], take};
        key <= key_in;
        seeded <= key ^ seed;
        a <= seeded ^ (seeded >> 30); // +2
        c <= b ^ (b >> 27);           // +14
        x <= d ^ (d >> 31);           // +26
    end
    pilot_mul64 hash1(clk, a, K1, {unused_b_hi,b});
    pilot_mul64 hash2(clk, c, K2, {unused_d_hi,d});

    // Partition, quadratic skew and bucket address. These two shifts
    // truncate independently, as in PilotIndex::locate.
    logic [31:0] part, r, square, r_q, diff, skew, offset;
    logic [31:0] base_b, base_b_q, base_s, base_s_q;
    logic [21:0] bucket;
    logic [31:0] unused_square_lo, unused_b_hi32, unused_s_hi, unused_offset_lo;
    pilot_mul partition(clk, x[63:32], PARTS, {part,r});                // +32
    pilot_mul square_r(clk, r, r, {square,unused_square_lo});            // +38
    pilot_mul bucket_base(clk, part, B, {unused_b_hi32,base_b});
    pilot_mul slot_base(clk, part, S, {unused_s_hi,base_s});
    pilot_delay #(32,7) align_r(clk, r, r_q);
    pilot_delay #(32,8) align_b(clk, base_b, base_b_q);
    pilot_delay #(32,36) align_s(clk, base_s, base_s_q);
    always_ff @(posedge clk) begin
        diff <= square - (square >> 2);
        skew <= diff + (r_q >> 2);                                     // +40
        bucket <= 22'(base_b_q + offset);                                   // +47
    end
    pilot_mul scale_b(clk, skew, B, {offset,unused_offset_lo});          // +46

    logic [7:0] pilot;
    pilot_memory #(8,PILOTS,14) pilots(clk, wr_pilot, 22'(write_addr),
                                      write_data[7:0], bucket, pilot);
    // The pilot scramble is a pure function of a byte. Elaborate its
    // entire 2 KiB ROM once, widening before adding one for pilot 255.
    function automatic [63:0] scramble(input logic [7:0] p);
        logic [63:0] z;
        begin
            z = (64'(p) + 64'd1) * 64'h9e3779b97f4a7c15;
            scramble = ((z ^ (z >> 30)) * K1) | 64'd1;
        end
    endfunction
    logic [63:0] constants [0:255];
    initial begin
        for (integer i = 0; i < 256; i++) constants[i] = scramble(8'(i));
    end
    logic [63:0] factor, factor_q, x_q, mixed, folded;
    logic [127:0] full_product;
    logic [31:0] mix, relative, unused_relative_lo;
    pilot_delay #(64,28) align_hash(clk, x, x_q);
    always_ff @(posedge clk) begin
        factor <= constants[pilot];                                    // +54
        factor_q <= factor;
        mixed <= x_q ^ factor;
        folded <= full_product[127:64] ^ full_product[63:0];            // +67
        mix <= folded[63:32] ^ folded[31:0];
    end
    pilot_mul64 fold(clk, mixed, factor_q, full_product);                // +66
    pilot_mul scale_s(clk, mix, S, {relative,unused_relative_lo});       // +74

    // raw < PARTS*S < 2^21. A direct slot and an overflow remap spend
    // the same six cycles in this stage, including the RAM output flop.
    logic [20:0] raw, direct, direct_q, mapped, slot, slot_q;
    logic [19:0] remap_addr;
    logic overflow, overflow_q, remapped, remapped_q;
    always_ff @(posedge clk) begin
        raw <= 21'(base_s_q + relative);                               // +75
        direct <= raw;
        overflow <= raw >= 21'(N);
        remap_addr <= (raw >= 21'(N)) ? 20'(raw - 21'(N)) : 0;
        slot <= overflow_q ? mapped : direct_q;                        // +83
        remapped <= overflow_q;
    end
    pilot_delay #(22,6) bypass(clk, {overflow,direct}, {overflow_q,direct_q});
    pilot_memory #(21,REMAPS,12) remap(clk, wr_remap, 20'(write_addr),
                                     write_data, remap_addr, mapped);

    // Compute a separate quotient from the original key. A tag mismatch
    // is conclusive. Only the external full-key check may certify a hit.
    logic [TAG_BITS-1:0] tag, expected;
    logic [63:0] unused_tag_hi;
    logic [63-TAG_BITS:0] unused_tag_lo;
    logic [TAG_BITS-1:0] fingerprint;
    pilot_mul64 quotient(clk, key ^ (key >> 31), 64'ha0761d6478bd642f,
                        {unused_tag_hi,fingerprint,unused_tag_lo});
    pilot_delay #(TAG_BITS,78) align_tag(clk, fingerprint, expected);
    pilot_delay #(22,6) align_slot(clk, {remapped,slot}, {remapped_q,slot_q});
    pilot_memory #(TAG_BITS,N,TAG_LOCAL) tags(clk, wr_tag,
        (TAG_LOCAL+8)'(write_addr), write_data[TAG_BITS-1:0],
        (TAG_LOCAL+8)'(slot), tag);
    always_ff @(posedge clk) begin
        candidate_valid <= !reset && valid[89];                        // +90
        candidate_slot <= slot_q;
        candidate_overflow <= remapped_q;
        candidate_verify <= tag == expected;
    end

    // The reservation window bounds both queues even if every query is
    // a true member and the verifier stops. Request and retirement heads
    // advance independently. Each reply waits until its candidate is at
    // the head. Negative candidates skip the external channel entirely.
    logic [63:0] keys [0:255];
    logic [21:0] results [0:255];
    logic [52:0] requests [0:255];
    logic [31:0] accepted, produced, head;
    logic [8:0] sent, queued, answered;
    wire [21:0] front = results[head[7:0]];
    wire [63:0] original = keys[head[7:0]];
    wire advance = !out_valid || out_ready;
    wire available = !reset && !protocol_error && head != produced;
    // On a protocol fault finish only a request already offered. Its
    // address stays at the queue head until the handshake or joint reset.
    logic held_request;
    assign req_epoch = epoch;
    assign req_valid = !reset && (held_request || (!protocol_error && sent != queued));
    assign {req_id,req_slot} = requests[sent[7:0]];
    assign rsp_ready = available && front[21] && sent != answered && advance;
    wire send = req_valid && req_ready;
    wire reply = rsp_ready && rsp_valid;
    wire pop = (available && !front[21] && advance) || reply;
    wire bad_id = rsp_id != head || rsp_epoch != epoch;
    wire bad_reply = reply && bad_id;
    wire enqueue = candidate_valid && candidate_verify && !protocol_error && !bad_reply;

    always_ff @(posedge clk) begin
        if (take) keys[accepted[7:0]] <= key_in;
        if (candidate_valid)
            results[produced[7:0]] <= {candidate_verify,candidate_slot};
        if (enqueue) requests[queued[7:0]] <= {produced,candidate_slot};
        held_request <= req_valid && !req_ready;
        if (reset) begin
            accepted <= 0;
            produced <= 0;
            head <= 0;
            pending <= 0;
            sent <= 0;
            queued <= 0;
            answered <= 0;
            protocol_error <= 0;
        end else begin
            pending <= pending + 9'(take) - 9'(out_valid && out_ready);
            if (take) accepted <= accepted + 1'b1;
            if (candidate_valid) produced <= produced + 1'b1;
            if (enqueue) queued <= queued + 1'b1;
            if (send) sent <= sent + 1'b1;
            if (reply) answered <= answered + 1'b1;
            if (bad_reply) protocol_error <= 1;
            if (pop) head <= head + 1'b1;
        end
    end

    // Backpressure holds both comparison stages. A malformed reply
    // poisons the stream until a coordinated reset of router and adapter.
    logic compare_valid, compare_error, comparing;
    logic [3:0] equal;
    logic [20:0] compare_slot;
    logic [31:0] compare_id, compare_book;
    wire match = compare_valid && comparing && !compare_error && (&equal);
    always_ff @(posedge clk) begin
        if (reset) begin
            compare_valid <= 0;
            out_valid <= 0;
            out_error <= 0;
            out_hit <= 0;
        end else if (advance) begin
            compare_valid <= pop;
            compare_error <= reply && (bad_id || rsp_error);
            comparing <= reply;
            compare_slot <= front[20:0];
            compare_id <= head;
            compare_book <= rsp_book;
            for (integer i = 0; i < 4; i++)
                equal[i] <= original[i*16 +: 16] == rsp_key[i*16 +: 16];
            out_valid <= compare_valid;
            out_error <= compare_valid && compare_error;
            out_hit <= match;
            out_slot <= compare_slot;
            out_id <= compare_id;
            out_book <= match ? compare_book : '1;
        end
    end
endmodule
