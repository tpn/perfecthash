// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
//
// Two independent exact lookups in a fixed 32,768-slot R11 image.
// Lane zero uses the low bits of each port. Supply a key and its
// PhPilotMix64(zero_extend(Key) ^ PH_R11_SEED) on the same edge.
//
// ValidIn at edge N produces ValidOut at N+12. Each valid result
// is a dense index on a hit or 16'hffff on a miss. Ignore invalid
// results. Assert synchronous Reset for at least one rising edge
// before use or to discard all pending requests.

`include "R11Config.svh"

module R11 (
    input  wire         Clock,
    input  wire         Reset,
    input  wire [1:0]   ValidIn,
    input  wire [127:0] Hash,
    input  wire [63:0]  Keys,
    output wire [1:0]   ValidOut,
    output wire [31:0]  Indexes
);

    localparam [14:0] Count = `PH_R11_COUNT;
    localparam integer Buckets = `PH_R11_BUCKETS;
    localparam integer PilotDepth = 1 << $clog2(Buckets);
    localparam integer BucketBits = (Buckets == 1) ? 1 : $clog2(Buckets);
    localparam integer RemapBits = $clog2(32768 - `PH_R11_COUNT);

    if (`PH_R11_VERSION != 1) begin : UnsupportedVersion
        initial $fatal(1, "Unsupported R11 image version");
    end

    for (genvar Lane = 0; Lane < 2; Lane = Lane + 1) begin : Lookups
        reg [7:0] Pilots [0:PilotDepth-1];
        reg [14:0] Remap [0:(1 << RemapBits)-1];
        reg [31:0] Ordered [0:32767];
        (* ram_style = "logic" *) reg [63:0] Weights [0:255];

        initial begin
            $readmemh("R11Pilots.hex", Pilots);
            $readmemh("R11Remap.hex", Remap);
            $readmemh("R11Keys.hex", Ordered);
            $readmemh("R11Weights.hex", Weights);
        end

        // Only validity needs reset. The datapath advances every cycle.
        reg [12:0] Valid;
        reg [31:0] Key [0:11];
        always @(posedge Clock) begin
            Valid <= Reset ? 13'd0 : {Valid[11:0], ValidIn[Lane]};
            Key[0] <= Keys[Lane*32+:32];
            for (integer Index = 1; Index < 12; Index = Index + 1) begin
                Key[Index] <= Key[Index-1];
            end
        end
        assign ValidOut[Lane] = Valid[12];

        // Stages 0 through 4 use the single-shard CompactPilot bucket.
        reg [63:0] Hash0, Hash1, Hash2, Hash3, Hash4;
        reg [31:0] Square1, Skew2;
        reg [BucketBits-1:0] Bucket3;
        reg [7:0] Pilot4;
        wire [63:0] Square = Hash0[63:32] * Hash0[63:32];
        wire [45:0] Bucket = Skew2 * Buckets;

        always @(posedge Clock) begin
            Hash0 <= Hash[Lane*64+:64];
            Hash1 <= Hash0;
            Hash2 <= Hash1;
            Hash3 <= Hash2;
            Hash4 <= Hash3;
            Square1 <= 32'(Square >> 32);
            Skew2 <= Square1 - (Square1 >> 2) + (Hash1[63:32] >> 2);
            Bucket3 <= BucketBits'(Bucket >> 32);
            Pilot4 <= Pilots[Bucket3];
        end

        // Stages 5 through 9 compute the R11 slot. The pilot is both
        // the weight address and the bias. Byte zero is least significant.
        reg [63:0] Hash5, Weights5, Bytes6, Weights6;
        reg [7:0] Pilot5, Pilot6, Pilot7;
        reg [15:0] Products7 [0:7];
        reg [31:0] Sum8;
        reg [14:0] Slot9;

        for (genvar Byte = 0; Byte < 8; Byte = Byte + 1) begin : Products
            always @(posedge Clock) begin
                Products7[Byte] <= Bytes6[Byte*8+:8] * Weights6[Byte*8+:8];
            end
        end

        // Four unsigned byte products fit in 18 bits. Place the high
        // group at bit 11, allowing overlap with the low group.
        wire [17:0] Low = {2'd0, Products7[0]} + {2'd0, Products7[1]} +
                          {2'd0, Products7[2]} + {2'd0, Products7[3]};
        wire [17:0] High = {2'd0, Products7[4]} + {2'd0, Products7[5]} +
                           {2'd0, Products7[6]} + {2'd0, Products7[7]};

        // Multiply by 0x9e3779b1 modulo 2^32 with shifts and adds.
        // Range reduction for 2^15 slots takes the top 15 bits.
        wire [31:0] Word = Sum8 - (Sum8 << 4) - (Sum8 << 6)
                         + (Sum8 << 9) - (Sum8 << 11) - (Sum8 << 15)
                         - (Sum8 << 19) + (Sum8 << 22) - (Sum8 << 25)
                         + (Sum8 << 29) + (Sum8 << 31);

        always @(posedge Clock) begin
            Hash5 <= Hash4;
            Weights5 <= Weights[Pilot4];
            Bytes6 <= Hash5 ^ (Hash5 << 32);
            Weights6 <= Weights5;
            Pilot5 <= Pilot4;
            Pilot6 <= Pilot5;
            Pilot7 <= Pilot6;
            Sum8 <= {24'd0, Pilot7} + {14'd0, Low} + {3'd0, High, 11'd0};
            Slot9 <= 15'(Word >> 17);
        end

        // Stages 10 through 12 remap overflow slots, read the candidate
        // key and compare all 32 bits before returning its dense index.
        wire [RemapBits-1:0] Offset = RemapBits'(Slot9 - Count);
        reg [14:0] Mapped10, Slot10, Dense11;
        wire [14:0] Dense10 = (Slot10 < Count) ? Slot10 : Mapped10;
        reg [31:0] Ordered11;
        reg [15:0] Result12;

        always @(posedge Clock) begin
            Mapped10 <= Remap[Offset];
            Slot10 <= Slot9;
            Dense11 <= Dense10;
            Ordered11 <= Ordered[Dense10];
            Result12 <= (Ordered11 == Key[11]) ? {1'b0, Dense11} : 16'hffff;
        end
        assign Indexes[Lane*16+:16] = Result12;
    end
endmodule
