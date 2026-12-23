// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// Single-clock, in-place reload of a bipartite Chm01 table. See README.md
// for the AXI4-Lite register map, ordering rules and image constraints.
`ifndef PH_RELOAD_TOP
module reload_router
`endif
#(
    parameter integer CAP_BANK1 = 16384,
    parameter integer CAP_BANK2 = 32768,
    parameter integer CAP_TAGS = 16384,
    parameter [87:0] BANK1_RAM_STYLE = 88'("block")
) (
    input logic clk, reset,
    input logic valid_in,
    output logic ready_in,
    input logic [63:0] key_in,
    output logic valid_out, hit_out,
    output logic [31:0] index_out, epoch_out,

    input logic wr_en,
    output logic wr_ready,
    input logic [1:0] wr_bank_sel,
    input logic [31:0] wr_addr,
    input logic [63:0] wr_data,

    input logic [31:0] s_axi_awaddr,
    input logic s_axi_awvalid,
    output logic s_axi_awready,
    input logic [31:0] s_axi_wdata,
    input logic [3:0] s_axi_wstrb,
    input logic s_axi_wvalid,
    output logic s_axi_wready,
    output logic [1:0] s_axi_bresp,
    output logic s_axi_bvalid,
    input logic s_axi_bready,
    input logic [31:0] s_axi_araddr,
    input logic s_axi_arvalid,
    output logic s_axi_arready,
    output logic [31:0] s_axi_rdata,
    output logic [1:0] s_axi_rresp,
    output logic s_axi_rvalid,
    input logic s_axi_rready
);
    localparam integer LATENCY = 47;
    localparam bit LUTRAM = BANK1_RAM_STYLE == "distributed";
    localparam logic [3:0] EMPTY = 0, RUN = 1, DRAIN = 2, QUIET = 3,
                           CONFIG = 4, VALIDATE = 5, LOAD = 6,
                           COMPLETE = 7, ARM = 8;
    localparam logic [31:0] FREEZE = 1, BEGIN_IMAGE = 2, SEAL = 4,
                            ACTIVATE = 8, RESUME_OLD = 16, READ_WORD = 32;
    localparam logic [9:0] BUS_ERR = 1, STATE_ERR = 2, CONFIG_ERR = 4,
                           DEPTH_ERR = 8, ADDR_ERR = 16, DATA_ERR = 32,
                           SHORT_ERR = 64, CONFLICT_ERR = 128, EPOCH_ERR = 256;

    // Physical word addresses are 16 bits. Never accept a configuration
    // larger than the implemented storage or the address representation.
    if (CAP_BANK1 < 1 || CAP_BANK1 > 65536 ||
        CAP_BANK2 < 1 || CAP_BANK2 > 65536 ||
        CAP_TAGS < 1 || CAP_TAGS > 65536) begin : bad_capacity
        initial $error("reload capacities must be in [1,65536]");
    end

    logic [3:0] state;
    logic [9:0] errors;
    logic [31:0] epoch;
    logic [5:0] busy;
    logic [31:0] cfg [0:15];
    logic [15:0] written;
    wire [2:0] hash_id = cfg[1][2:0];
    wire fast_range = cfg[1][3];
    wire assigned16 = cfg[1][4];
    wire identity = cfg[1][5];
    wire [31:0] n = cfg[2];
    wire [31:0] index_mask = cfg[3];
    wire [31:0] m1 = cfg[9];
    wire [31:0] m2 = cfg[10];
    wire [31:0] mask1 = cfg[11];
    wire [31:0] mask2 = cfg[12];
    wire [63:0] bitmap = {cfg[14], cfg[13]};
    wire streaming = cfg[15][0];
    wire maintenance = cfg[15][1];

    // Independent address/data holding registers. One transaction may
    // occupy each direction. Capturing the state on both beats prevents
    // a write started during drain from acquiring permission later.
    logic aw_full, w_full;
    logic [3:0] aw_state, w_state;
    logic [31:0] awaddr, wdata;
    logic [3:0] wstrb;
    assign s_axi_awready = !reset && !aw_full && !s_axi_bvalid;
    assign s_axi_wready = !reset && !w_full && !s_axi_bvalid;
    assign s_axi_arready = !reset && !s_axi_rvalid;
    // Register the permission and decode result before distributing it
    // to the configuration, memory and state machine enables. Both beats
    // remain held until the command executes on the following edge.
    logic execute;
    logic [9:0] checked_error;
    wire read_csr = s_axi_arvalid && s_axi_arready;

    logic [1:0] cursor_bank, next_bank;
    logic [31:0] cursor, next_addr, tag_low;
    logic tag_half, load_fault, read_valid;
    logic [5:0] read_pipe;
    logic [63:0] read_data;
    logic [31:0] count [0:2];
    logic [2:0] write_a, write_b;
    logic [15:0] write_addr;
    logic [63:0] write_data;
    wire writing = |write_a || |write_b;
    wire reading = |read_pipe;
    wire occupied = writing || reading;
    wire frozen = state != RUN;
    wire drained = frozen && state != DRAIN;
    wire active = state == RUN || state == DRAIN || state == QUIET;
    wire complete = state == COMPLETE || state == ARM;
    wire cursor_access = state == QUIET || state == LOAD || state == COMPLETE;

    // Sequential coverage in local word addresses prevents missing,
    // repeated or stale entries. Count a write only after the RAM edge.
    assign wr_ready = !reset && state == LOAD && streaming && !load_fault &&
                      !reading && !aw_full && !w_full && next_bank != 3;
    wire stream_take = wr_en && wr_ready;
    wire [1:0] bank = streaming ? wr_bank_sel : cursor_bank;
    wire [31:0] address = streaming ? wr_addr : cursor;
    wire [63:0] data = streaming ? wr_data :
                       {wdata, cursor_bank == 2 ? tag_low : wdata};
    wire [31:0] limit = bank == 0 ? m1 : bank == 1 ? m2 : n;
    wire bad_data = bank != 2 && ((streaming && |data[63:32]) ||
                                  (assigned16 && |data[31:16]));
    wire [9:0] transfer_error =
        bank != next_bank || bank == 3 || address != next_addr ? ADDR_ERR :
        bad_data ? DATA_ERR : 0;

    // The 16 required configuration words skip the read-only alias 0x54.
    function automatic logic is_config(input logic [31:0] offset);
        is_config = offset[1:0] == 0 && offset >= 'h30 &&
                    offset <= 'h70 && offset != 'h54;
    endfunction
    function automatic logic [3:0] slot(input logic [31:0] offset);
        slot = offset[5:2] - (offset > 'h54 ? 4'd13 : 4'd12);
    endfunction

    logic [9:0] write_error;
    always_comb begin
        write_error = 0;
        if (wstrb != '1 && wstrb != 0) write_error = BUS_ERR;
        else if (aw_state != state || w_state != state) write_error = STATE_ERR;
        else if (is_config(awaddr)) begin
            if (state != CONFIG) write_error = STATE_ERR;
            else if ((awaddr == 'h34 && |wdata[31:6]) ||
                     (awaddr == 'h70 && |wdata[31:2])) write_error = CONFIG_ERR;
        end else case (awaddr)
            'h04: begin
                if (occupied) write_error = CONFLICT_ERR;
                else case (wdata)
                    FREEZE: if (state != RUN) write_error = STATE_ERR;
                    BEGIN_IMAGE: if (!(state == EMPTY || state == QUIET ||
                                       state == CONFIG || state == LOAD ||
                                       state == COMPLETE)) write_error = STATE_ERR;
                    SEAL: if (state != CONFIG) write_error = STATE_ERR;
                    ACTIVATE: if (state != COMPLETE) write_error = SHORT_ERR;
                              else if (errors != 0) write_error = STATE_ERR;
                    RESUME_OLD: if (state != QUIET) write_error = STATE_ERR;
                    READ_WORD: if (!cursor_access || tag_half)
                                   write_error = STATE_ERR;
                               else if (cursor >= count[cursor_bank])
                                   write_error = ADDR_ERR;
                    default: write_error = BUS_ERR;
                endcase
            end
            'h0c: if (|wdata[31:10]) write_error = BUS_ERR;
            'h74, 'h78: begin
                if (!cursor_access || tag_half || occupied) write_error = STATE_ERR;
                else if (awaddr == 'h74 && wdata > 2) write_error = ADDR_ERR;
            end
            'h7c, 'h80: begin
                if (state != LOAD || streaming || occupied) write_error = STATE_ERR;
                else if ((awaddr == 'h80) != tag_half) write_error = CONFLICT_ERR;
                else write_error = transfer_error;
            end
            default: write_error = BUS_ERR;
        endcase
        if (wstrb == 0 && (is_config(awaddr) || awaddr == 'h04 ||
            awaddr == 'h0c || awaddr == 'h74 || awaddr == 'h78 ||
            awaddr == 'h7c || awaddr == 'h80)) write_error = 0;
    end
    // An independent read can set BUS_ERR on the decode or execution
    // edge. Recheck the error interlock before accepting ACTIVATE.
    logic read_error;
    wire activation_blocked = awaddr == 'h04 && wdata == ACTIVATE &&
        wstrb == '1 && (|errors || (read_csr && read_error));
    wire write_ok = checked_error == 0 && !activation_blocked;
    wire apply_write = execute && wstrb == '1 && checked_error == 0;
    wire command = apply_write && awaddr == 'h04;
    wire start_image = command && wdata == BEGIN_IMAGE;
    wire indirect_write = apply_write &&
        ((awaddr == 'h7c && cursor_bank != 2) || awaddr == 'h80);
    wire push = (stream_take && transfer_error == 0) || indirect_write;

    logic [31:0] rdata;
    always_comb begin
        read_error = 0;
        rdata = 0;
        if (is_config(s_axi_araddr)) rdata = cfg[slot(s_axi_araddr)];
        else case (s_axi_araddr)
            'h00: rdata = 32'h50480001;
            'h08: rdata = {21'b0, |errors, read_valid, complete,
                           occupied || tag_half, active, drained, frozen, state};
            'h0c: rdata = 32'(errors);
            'h10: rdata = epoch;
            'h14: rdata = 32'(busy);
            'h18: rdata = LATENCY;
            'h1c: rdata = {20'b0, !LUTRAM, LUTRAM, 10'h3ff};
            'h20: rdata = CAP_BANK1;
            'h24: rdata = CAP_BANK2;
            'h28: rdata = CAP_TAGS;
            'h2c: rdata = epoch + 1;
            'h54: rdata = cfg[6];
            'h74: rdata = 32'(cursor_bank);
            'h78: rdata = cursor;
            'h84: rdata = count[0];
            'h88: rdata = count[1];
            'h8c: rdata = count[2];
            'h90: rdata = read_data[31:0];
            'h94: rdata = read_data[63:32];
            'h98: rdata = 32'(written);
            default: read_error = 1;
        endcase
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            execute <= 0;
            aw_full <= 0;
            w_full <= 0;
            s_axi_bvalid <= 0;
            s_axi_rvalid <= 0;
        end else begin
            execute <= aw_full && w_full && !execute;
            checked_error <= write_error;
            if (s_axi_awvalid && s_axi_awready) begin
                aw_full <= 1;
                awaddr <= s_axi_awaddr;
                aw_state <= state;
            end
            if (s_axi_wvalid && s_axi_wready) begin
                w_full <= 1;
                wdata <= s_axi_wdata;
                wstrb <= s_axi_wstrb;
                w_state <= state;
            end
            if (execute) begin
                aw_full <= 0;
                w_full <= 0;
                s_axi_bvalid <= 1;
                s_axi_bresp <= write_ok ? 2'b00 : 2'b10;
            end else if (s_axi_bready) s_axi_bvalid <= 0;
            if (read_csr) begin
                s_axi_rvalid <= 1;
                s_axi_rdata <= rdata;
                s_axi_rresp <= read_error ? 2'b10 : 2'b00;
            end else if (s_axi_rready) s_axi_rvalid <= 0;
        end
    end

    // SEAL validates the frozen image and expands the bitmap once in
    // ascending order. Only a 64:1 mux per destination remains in the
    // query pipeline. Unselected lanes produce zero.
    logic [6:0] scan, selected;
    logic [5:0] source [0:31];
    logic [31:0] enabled;
    // The configuration is stable throughout the 64-cycle scan. Break
    // the full-width carry chains before comparing and combining errors.
    logic [31:0] last1, last2, last_key, mask_plus_one, next_epoch;
    logic [32:0] vertices;
    logic [9:0] static_error;
    always_ff @(posedge clk) begin
        last1 <= m1 - 1;
        last2 <= m2 - 1;
        last_key <= n - 1;
        mask_plus_one <= index_mask + 1;
        next_epoch <= epoch + 1;
        vertices <= {1'b0,m1} + {1'b0,m2};
    end
    wire [9:0] config_error = static_error != 0 ? static_error :
        selected == 0 || selected > 32 ? CONFIG_ERR : 0;
    wire scan_done = state == VALIDATE && scan == 64;
    wire select_bit = identity ? scan < 32 : bitmap[scan[5:0]];
    always_ff @(posedge clk) begin
        static_error <= 0;
        if (!(&written)) static_error <= SHORT_ERR;
        else if (cfg[0] != next_epoch) static_error <= EPOCH_ERR;
        else if (m1 == 0 || m1 > CAP_BANK1 || m2 == 0 || m2 > CAP_BANK2 ||
                 n == 0 || n > CAP_TAGS || last_key > index_mask ||
                 vertices <= {1'b0,n}) static_error <= DEPTH_ERR;
        else if (hash_id > 5 || (maintenance && (streaming || LUTRAM)) ||
                 (assigned16 && |index_mask[31:16]) ||
                 (index_mask & mask_plus_one) != 0 ||
                 (identity && bitmap != 0))
            static_error <= CONFIG_ERR;
        else if (fast_range) begin
            if (m1 < 16 || m2 < 16 || mask1 != 0 || mask2 != 0 ||
                index_mask != (assigned16 ? 32'hffff : 32'hffffffff))
                static_error <= CONFIG_ERR;
        end else if (mask1 != last1 || mask2 != last2 ||
                     (mask1 & m1) != 0 || (mask2 & m2) != 0)
            static_error <= CONFIG_ERR;
    end

    wire [9:0] clear_errors = start_image ? '1 :
        apply_write && awaddr == 'h0c ? wdata[9:0] : 0;
    wire [9:0] set_errors = (execute ? checked_error : 10'b0) |
        (read_csr && read_error ? BUS_ERR : 10'b0) |
        (scan_done ? config_error : 10'b0) |
        (stream_take ? transfer_error : 10'b0);

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= EMPTY;
            epoch <= 0;
            errors <= 0;
        end else begin
            errors <= (errors & ~clear_errors) | set_errors;
            if (state == DRAIN && busy == 0) state <= QUIET;
            if (scan_done) state <= config_error == 0 ? LOAD : CONFIG;
            if (writing && next_bank == 3) state <= COMPLETE;
            if (state == ARM) begin
                epoch <= cfg[0];
                state <= RUN;
            end
            if (command) begin
                case (wdata)
                    FREEZE: state <= DRAIN;
                    BEGIN_IMAGE: state <= CONFIG;
                    SEAL: state <= VALIDATE;
                    ACTIVATE: if (!activation_blocked) state <= ARM;
                    RESUME_OLD: state <= RUN;
                    default: ; // READ_WORD leaves the state unchanged.
                endcase
            end
        end

        if (reset || start_image) begin
            written <= 0;
            for (integer i = 0; i < 16; i++) cfg[i] <= 0;
        end else if (apply_write) begin
            // One constant compare per register avoids a dynamic bit
            // insertion and carry chain on the coverage bitmap.
            for (integer i = 0; i < 16; i++) begin
                if (awaddr == 32'h30 + 4*i + (i >= 9 ? 4 : 0)) begin
                    cfg[i] <= wdata;
                    written[i] <= 1;
                end
            end
        end
        if (command && wdata == SEAL) begin
            scan <= 0;
            selected <= 0;
            enabled <= 0;
        end else if (state == VALIDATE && !scan_done) begin
            scan <= scan + 1;
            if (select_bit) begin
                if (selected < 32) begin
                    source[selected[4:0]] <= scan[5:0];
                    enabled[selected[4:0]] <= 1;
                end
                selected <= selected + 1;
            end
        end
    end

    // A and B write enables are separately registered. This also lets
    // synthesis infer two physical read/write ports on each BRAM.
    logic [31:0] bank1_rdata_q, bank2_rdata_q;
    logic [63:0] tag_rdata_q;
    always_ff @(posedge clk) begin
        if (reset || start_image) begin
            cursor <= 0;
            cursor_bank <= 0;
            tag_half <= 0;
            next_addr <= 0;
            next_bank <= 0;
            load_fault <= 0;
            for (integer i = 0; i < 3; i++) count[i] <= 0;
            write_a <= 0;
            write_b <= 0;
            read_valid <= 0;
            read_data <= 0;
            read_pipe <= 0;
        end else begin
            write_a <= (push && !maintenance) ? 3'b001 << bank : 0;
            write_b <= (push && maintenance) ? 3'b001 << bank : 0;
            if (stream_take && transfer_error != 0) load_fault <= 1;
            if (apply_write && awaddr == 'h74) cursor_bank <= wdata[1:0];
            if (apply_write && awaddr == 'h78) cursor <= wdata;
            if (apply_write && awaddr == 'h7c && cursor_bank == 2) begin
                tag_low <= wdata;
                tag_half <= 1;
            end
            if (push) begin
                write_addr <= address[15:0];
                write_data <= data;
                tag_half <= 0;
                next_addr <= next_addr + 1;
                if (next_addr + 1 == limit) begin
                    next_addr <= 0;
                    next_bank <= next_bank + 1;
                end
            end
            if (writing && !streaming) cursor <= cursor + 1;
            for (integer i = 0; i < 3; i++)
                if (write_a[i] || write_b[i]) count[i] <= 32'(write_addr) + 1;

            read_pipe <= {read_pipe[4:0], command && wdata == READ_WORD};
            if (command && wdata == READ_WORD) read_valid <= 0;
            if (read_pipe[5]) begin
                read_valid <= 1;
                case (cursor_bank)
                    0: read_data <= {32'b0, bank1_rdata_q};
                    1: read_data <= {32'b0, bank2_rdata_q};
                    default: read_data <= tag_rdata_q;
                endcase
            end
        end
    end

    // Inputs accepted on the FREEZE execution edge retain the old epoch.
    // A response retires at the edge that registers valid_out. No output
    // backpressure. Epoch and table controls are stable through DRAIN.
    logic [LATENCY-1:0] valid;
    wire take = valid_in && ready_in;
    wire retire = valid[LATENCY-1];
    assign ready_in = !reset && state == RUN;
    always_ff @(posedge clk) begin
        if (reset) begin
            busy <= 0;
            valid <= 0;
        end else begin
            valid <= {valid[LATENCY-2:0], take};
            if (take && !retire) busy <= busy + 1;
            if (!take && retire) busy <= busy - 1;
        end
    end

    logic [63:0] keys [0:45];
    logic [31:0] projected;
    always_ff @(posedge clk) begin
        keys[0] <= key_in;
        for (integer i = 1; i <= 45; i++) keys[i] <= keys[i-1];
    end
    for (genvar i = 0; i < 32; i++) begin : projection
        logic [15:0] groups;
        logic [3:0] quarters;
        always_ff @(posedge clk) begin
            for (integer j = 0; j < 16; j++)
                groups[j] <= keys[0][4*j + 32'(source[i][1:0])];
            for (integer j = 0; j < 4; j++)
                quarters[j] <= groups[4*j + 32'(source[i][3:2])];
            projected[i] <= enabled[i] && quarters[source[i][5:4]];
        end
    end

    logic [15:0] addr1, addr2, tag_addr;
    reload_lane leg1(
        .clk(clk), .projected(projected), .seed(cfg[4]), .extra(cfg[7]),
        .elements(m1), .bank_mask(mask1), .shift_r(cfg[6][4:0]),
        .shift_rx(cfg[6][4:0]), .rotation(cfg[6][12:8]),
        .hash_id(hash_id), .fast_range(fast_range), .addr(addr1)
    );
    reload_lane leg2(
        .clk(clk), .projected(projected), .seed(cfg[5]), .extra(cfg[8]),
        .elements(m2), .bank_mask(mask2), .shift_r(cfg[6][12:8]),
        .shift_rx(cfg[6][4:0]), .rotation(cfg[6][20:16]),
        .hash_id(hash_id), .fast_range(fast_range), .addr(addr2)
    );

    wire [15:0] host_addr = reading ? cursor[15:0] : write_addr;
    wire [2:0] read_en = read_pipe[0] ? 3'b001 << cursor_bank : 0;
    wire [2:0] wa = reset ? 0 : write_a;
    wire [2:0] wb = reset ? 0 : write_b;
    reload_memory #(.CAPACITY(CAP_BANK1), .DISTRIBUTED(LUTRAM)) bank1(
        clk, wa[0], wb[0], read_en[0], host_addr, addr1,
        write_data[31:0], bank1_rdata_q
    );
    reload_memory #(.CAPACITY(CAP_BANK2)) bank2(
        clk, wa[1], wb[1], read_en[1], host_addr, addr2,
        write_data[31:0], bank2_rdata_q
    );
    reload_memory #(.WIDTH(64), .CAPACITY(CAP_TAGS)) tags(
        clk, wa[2], wb[2], read_en[2], host_addr, tag_addr,
        write_data, tag_rdata_q
    );

    // Edges 37-47. Range-check the whole candidate before narrowing the
    // tag address. The raw candidate is returned even for a nonmember.
    logic [31:0] sum, candidate [38:46];
    logic [46:39] in_range;
    logic [3:0] equal;
    always_ff @(posedge clk) begin
        sum <= bank1_rdata_q + bank2_rdata_q;
        candidate[38] <= sum & index_mask;
        for (integer i = 39; i <= 46; i++) candidate[i] <= candidate[i-1];
        in_range <= {in_range[45:39], candidate[38] < n};
        tag_addr <= in_range[39] ? candidate[39][15:0] : 0;
        for (integer i = 0; i < 4; i++)
            equal[i] <= tag_rdata_q[16*i +: 16] == keys[45][16*i +: 16];
        index_out <= candidate[46];
        epoch_out <= epoch;
        valid_out <= !reset && retire;
        hit_out <= !reset && retire && in_range[46] && (&equal);
    end
endmodule
