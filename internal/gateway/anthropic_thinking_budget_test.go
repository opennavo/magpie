package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

// budgetRelay is Command Code's Provider API as ZCode's DeepSeek V4.1
// Flash requests found it: thinking "enabled" with no budget_tokens is 400
// "Invalid input at thinking", and with one it answers.
type budgetRelay struct {
	mu        sync.Mutex
	bodies    []map[string]any
	refuseAll bool // Command Code refusing the top-level field, budget or none
}

func (v *budgetRelay) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	b, _ := io.ReadAll(r.Body)
	var m map[string]any
	json.Unmarshal(b, &m)
	v.mu.Lock()
	v.bodies = append(v.bodies, m)
	v.mu.Unlock()
	th, _ := m["thinking"].(map[string]any)
	budget, _ := th["budget_tokens"].(float64)
	if th != nil && (v.refuseAll || th["type"] == "enabled" && budget <= 0) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		io.WriteString(w, `{"type":"error","error":{"type":"invalid_request_error","message":"Invalid input at thinking"}}`)
		return
	}
	io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","model":"m1","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)
}

func (v *budgetRelay) all() []map[string]any {
	v.mu.Lock()
	defer v.mu.Unlock()
	return append([]map[string]any{}, v.bodies...)
}

// A client that asks thinking "enabled" with no budget (ZCode's model
// options, when its level maps no budget) is refused by Command Code's
// Provider API; magpie asks again with the budget the request's effort
// names, and from then on sends it from the start.
func TestThinkingBudgetFilledWhenRefused(t *testing.T) {
	fresh(t)
	pid := "commandcode-filled"
	up := &budgetRelay{}
	srv := httptest.NewServer(up)
	t.Cleanup(srv.Close)
	if err := provider.Save(provider.Provider{ID: pid, Name: "Command Code", Key: "k", Anthropic: srv.URL,
		Models: []string{"deepseek-v4.1-flash"}}); err != nil {
		t.Fatal(err)
	}
	body := `{"model":"` + pid + `/deepseek-v4.1-flash","max_tokens":128000,` +
		`"thinking":{"type":"enabled"},"output_config":{"effort":"high"},` +
		`"messages":[{"role":"user","content":"say ok"}]}`
	h := New().Handler() // one gateway, which learns
	post := func() (int, string) {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(body)))
		return rec.Code, rec.Body.String()
	}
	code, out := post()
	if code != 200 {
		t.Fatalf("status %d: %s", code, out)
	}
	sent := up.all()
	if len(sent) != 2 {
		t.Fatalf("relay asked %d times, want again after its 400", len(sent))
	}
	if got := sent[1]["thinking"].(map[string]any)["budget_tokens"]; got != float64(24000) {
		t.Fatalf("budget_tokens = %v, want the request's effort high (24000)", got)
	}
	// learned: the next request goes with the budget the first time
	if code, out = post(); code != 200 {
		t.Fatalf("status %d: %s", code, out)
	}
	if sent = up.all(); len(sent) != 3 {
		t.Fatalf("relay asked %d times, want once more", len(sent)-2)
	}
	if got := sent[2]["thinking"].(map[string]any)["budget_tokens"]; got != float64(24000) {
		t.Fatalf("budget_tokens = %v, want the learned one (24000)", got)
	}
}

// A request that already names a budget is sent as it came: the refusal
// is about thinking with none, not about the budget's size.
func TestThinkingBudgetKeptWhatWasAsked(t *testing.T) {
	fresh(t)
	pid := "commandcode-kept"
	up := &budgetRelay{}
	srv := httptest.NewServer(up)
	t.Cleanup(srv.Close)
	if err := provider.Save(provider.Provider{ID: pid, Name: "Command Code", Key: "k", Anthropic: srv.URL,
		Models: []string{"deepseek-v4.1-flash"}}); err != nil {
		t.Fatal(err)
	}
	body := `{"model":"` + pid + `/deepseek-v4.1-flash","max_tokens":128000,` +
		`"thinking":{"type":"enabled","budget_tokens":2048},` +
		`"messages":[{"role":"user","content":"say ok"}]}`
	rec := httptest.NewRecorder()
	New().Handler().ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(body)))
	if rec.Code != 200 {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}
	sent := up.all()
	if len(sent) != 1 {
		t.Fatalf("relay asked %d times, want once", len(sent))
	}
	if got := sent[0]["thinking"].(map[string]any)["budget_tokens"]; got != float64(2048) {
		t.Fatalf("budget_tokens = %v, want the 2048 asked", got)
	}
}

// With no effort to name, a budget is the least Anthropic takes, and
// max_tokens is raised past it, as thinking "enabled" must be below it.
func TestThinkingBudgetLeastBelowMaxTokens(t *testing.T) {
	fresh(t)
	pid := "commandcode-least"
	up := &budgetRelay{}
	srv := httptest.NewServer(up)
	t.Cleanup(srv.Close)
	if err := provider.Save(provider.Provider{ID: pid, Name: "Command Code", Key: "k", Anthropic: srv.URL,
		Models: []string{"deepseek-v4.1-flash"}}); err != nil {
		t.Fatal(err)
	}
	body := `{"model":"` + pid + `/deepseek-v4.1-flash","max_tokens":16,` +
		`"thinking":{"type":"enabled"},` +
		`"messages":[{"role":"user","content":"say ok"}]}`
	rec := httptest.NewRecorder()
	New().Handler().ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(body)))
	if rec.Code != 200 {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}
	sent := up.all()
	if len(sent) != 2 {
		t.Fatalf("relay asked %d times, want again after its 400", len(sent))
	}
	if got := sent[1]["thinking"].(map[string]any)["budget_tokens"]; got != float64(1024) {
		t.Fatalf("budget_tokens = %v, want the least (1024)", got)
	}
	if got := sent[1]["max_tokens"]; got != float64(1040) {
		t.Fatalf("max_tokens = %v, want 1040, past the budget", got)
	}
}

// A field refused again with a budget in it (ggbdpq's #8255 patch: Command
// Code turned "adaptive" and "disabled" away too) is left out from then on;
// the request's effort and its messages' thinking blocks stay.
func TestThinkingFieldStrippedWhenStillRefused(t *testing.T) {
	fresh(t)
	pid := "commandcode-field"
	up := &budgetRelay{refuseAll: true}
	srv := httptest.NewServer(up)
	t.Cleanup(srv.Close)
	if err := provider.Save(provider.Provider{ID: pid, Name: "Command Code", Key: "k", Anthropic: srv.URL,
		Models: []string{"deepseek-v4.1-flash"}}); err != nil {
		t.Fatal(err)
	}
	body := `{"model":"` + pid + `/deepseek-v4.1-flash","max_tokens":128000,` +
		`"thinking":{"type":"enabled"},"output_config":{"effort":"high"},` +
		`"messages":[{"role":"user","content":"say ok"},` +
		`{"role":"assistant","content":[{"type":"thinking","thinking":"earlier","signature":""},{"type":"text","text":"ok"}]}]}`
	rec := httptest.NewRecorder()
	New().Handler().ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(body)))
	if rec.Code != 200 {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}
	sent := up.all()
	if len(sent) != 3 {
		t.Fatalf("relay asked %d times, want again with a budget and then without thinking", len(sent))
	}
	if _, ok := sent[2]["thinking"]; ok {
		t.Fatalf("thinking still sent after the field was refused twice: %v", sent[2])
	}
	if got := sent[2]["output_config"].(map[string]any)["effort"]; got != "high" {
		t.Fatalf("output_config.effort = %v, want the high asked", got)
	}
	msgs := sent[2]["messages"].([]any)
	block := msgs[1].(map[string]any)["content"].([]any)[0].(map[string]any)
	if block["thinking"] != "earlier" {
		t.Fatalf("the message's thinking block was lost: %v", msgs)
	}
}

// #8255's other two shapes: "adaptive" (effort max) and "disabled" (effort
// low) carry no budget, so the first refusal teaches the field to be left
// out; the text, tool calls and the earlier thinking block stay.
func TestThinkingFieldDroppedForAdaptiveAndDisabled(t *testing.T) {
	for _, tc := range []struct{ name, th string }{
		{"adaptive", `{"type":"adaptive","display":"summarized"}`},
		{"disabled", `{"type":"disabled"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fresh(t)
			pid := "commandcode-" + tc.name
			up := &budgetRelay{refuseAll: true}
			srv := httptest.NewServer(up)
			t.Cleanup(srv.Close)
			if err := provider.Save(provider.Provider{ID: pid, Name: "Command Code", Key: "k", Anthropic: srv.URL,
				Models: []string{"deepseek-v4.1-flash"}}); err != nil {
				t.Fatal(err)
			}
			body := `{"model":"` + pid + `/deepseek-v4.1-flash","max_tokens":128000,` +
				`"thinking":` + tc.th + `,"output_config":{"effort":"max"},` +
				`"messages":[{"role":"user","content":"say ok"},` +
				`{"role":"assistant","content":[{"type":"thinking","thinking":"earlier","signature":""},{"type":"text","text":"ok"}]}]}`
			rec := httptest.NewRecorder()
			New().Handler().ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(body)))
			if rec.Code != 200 {
				t.Fatalf("status %d: %s", rec.Code, rec.Body)
			}
			sent := up.all()
			if len(sent) != 2 {
				t.Fatalf("relay asked %d times, want once more without the field", len(sent))
			}
			if _, ok := sent[1]["thinking"]; ok {
				t.Fatalf("thinking still sent: %v", sent[1])
			}
			msgs := sent[1]["messages"].([]any)
			block := msgs[1].(map[string]any)["content"].([]any)[0].(map[string]any)
			if block["thinking"] != "earlier" {
				t.Fatalf("the message's thinking block was lost: %v", msgs)
			}
		})
	}
}
