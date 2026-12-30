package proxy

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"strings"
	"testing"
)

// baseBody (upstream model name) and baseProxyBody (the client's alias) must
// change together: a rewrite of only one makes direct and proxy/AIR routes send
// different requests. setBaseBody in orchestrator.go is the only place allowed
// to assign them.
func TestBaseBodiesAreAssignedOnlyInSetBaseBody(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	setters := 0
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		ast.Inspect(file, func(n ast.Node) bool {
			assign, ok := n.(*ast.AssignStmt)
			if !ok {
				return true
			}
			for _, lhs := range assign.Lhs {
				ident, ok := lhs.(*ast.Ident)
				if !ok {
					continue
				}
				switch ident.Name {
				case "setBaseBody":
					setters++
					return false // the assignments inside it are the allowed ones
				case "baseBody", "baseProxyBody":
					t.Errorf("%s: %s is assigned directly; use setBaseBody", fset.Position(ident.Pos()), ident.Name)
				}
			}
			return true
		})
	}
	if setters != 1 {
		t.Errorf("found %d definitions of setBaseBody, want 1; update this test if it moved", setters)
	}
}
