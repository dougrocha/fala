package main

import "core:net"
import "core:strings"
import "core:testing"
import "core:thread"
import "core:time"

@(test)
a_request_in_several_packets_is_read_whole :: proc(t: ^testing.T) {
	buf: [256]u8
	head, body, ok := read_parts(t, buf[:], {"POST /x HTTP/1.1\r\nContent-Le", "ngth: 5\r\n\r", "\nhe", "llo"})
	testing.expect(t, ok)
	testing.expect_value(t, head, "POST /x HTTP/1.1\r\nContent-Length: 5")
	testing.expect_value(t, string(body), "hello")
}

@(test)
a_content_length_past_the_buffer_is_refused :: proc(t: ^testing.T) {
	buf: [256]u8
	_, _, ok := read_parts(t, buf[:], {"POST /x HTTP/1.1\r\nContent-Length: 9223372036854775807\r\n\r\n"})
	testing.expect(t, !ok)
}

@(test)
a_header_value_is_found_after_bytes_that_are_not_utf8 :: proc(t: ^testing.T) {
	// each bad byte is longer in lowercased text
	bad: [60]u8 = 0xFF
	for n in ([]int{0, 1, 60}) {
		headers := strings.concatenate(
			{"GET / HTTP/1.1\r\nX-A: ", string(bad[:n]), "\r\nX-Conversation-Id: abcdef\r\nX-B: c"},
			context.temp_allocator,
		)
		testing.expect_value(t, header_value(headers, "x-conversation-id:"), "abcdef")
	}
}

// read_parts sends each part as its own packet to read_http_request.
@(private = "file")
read_parts :: proc(t: ^testing.T, buf: []u8, parts: []string) -> (head: string, body: []u8, ok: bool) {
	listener, listen_err := net.listen_tcp({net.IP4_Loopback, 0})
	if !testing.expect_value(t, listen_err, nil) do return
	defer net.close(listener)
	endpoint, _ := net.bound_endpoint(listener)

	client, dial_err := net.dial_tcp(endpoint)
	if !testing.expect_value(t, dial_err, nil) do return
	server, _, accept_err := net.accept_tcp(listener)
	if !testing.expect_value(t, accept_err, nil) do return
	defer net.close(server)

	sender := thread.create_and_start_with_poly_data2(client, parts, proc(client: net.TCP_Socket, parts: []string) {
		for part in parts {
			net.send_tcp(client, transmute([]u8)part)
			time.sleep(20 * time.Millisecond)
		}
		net.close(client)
	})
	defer {
		thread.join(sender)
		thread.destroy(sender)
	}

	return read_http_request(server, buf)
}
