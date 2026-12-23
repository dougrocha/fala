package inference

import "core:testing"
import "core:time"

import "lib:llama"

@(test)
a_chat_gets_only_its_own_slot_or_a_free_one :: proc(t: ^testing.T) {
	busy: Pending
	slots: [N_SEQ]Slot
	testing.expect_value(t, find_slot(&slots, "a"), 0)

	names := [N_SEQ]string{"a", "b", "c", "d"}
	for &slot, s in slots {
		slot.chat_id = names[s]
		slot.last_use = time.Tick{i64(10 - s)}
	}
	testing.expect_value(t, find_slot(&slots, "c"), 2)
	// a new chat or an untracked request evicts the least recently used one
	testing.expect_value(t, find_slot(&slots, "x"), 3)
	testing.expect_value(t, find_slot(&slots, ""), 3)

	slots[3].pending = &busy
	testing.expect_value(t, find_slot(&slots, "d"), -1)
	testing.expect_value(t, find_slot(&slots, "x"), 2)

	slots[1].chat_id = ""
	testing.expect_value(t, find_slot(&slots, "x"), 1)

	for &slot in slots do slot.pending = &busy
	testing.expect_value(t, find_slot(&slots, "x"), -2)
}

@(test)
the_cache_is_reused_only_for_the_same_tokens :: proc(t: ^testing.T) {
	tokens := []llama.Token{1, 2, 3}
	testing.expect(t, tokens_have_prefix(tokens, {}))
	testing.expect(t, tokens_have_prefix(tokens, {1, 2}))
	testing.expect(t, tokens_have_prefix(tokens, {1, 2, 3}))
	testing.expect(t, !tokens_have_prefix(tokens, {1, 9}))
	testing.expect(t, !tokens_have_prefix(tokens, {1, 2, 3, 4}))
}

@(test)
only_an_incomplete_last_character_is_held_back :: proc(t: ^testing.T) {
	testing.expect_value(t, complete_utf8("a\xffb"), "a\xffb")
	testing.expect_value(t, complete_utf8("a\xe2\x82\xac"), "a\xe2\x82\xac")
	testing.expect_value(t, complete_utf8("a\xe2\x82"), "a")
	testing.expect_value(t, complete_utf8("\xc3"), "")
}
