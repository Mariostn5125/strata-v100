"""Build the the V100 host comparison tool against the local llama.cpp Ninja build.

The source and build of llama.cpp stay read-only. Link its existing objects,
substituting one private loader object for the expert-only comparison.
"""
from pathlib import Path
import argparse
import shlex
import subprocess as sp


def insert_once(text, anchor, before):
    if text.count(anchor) != 1:
        raise ValueError(f"Unexpected llama.cpp loader version near {anchor}")
    return text.replace(anchor, before + anchor)


def loader(text, keep=None, mixed=False):
    text = insert_once(text, '        size_t n_skipped = 0;', '''
        // The extra file is Strata's reformatted trunk. Take only the 20
        // requantized expert tensors. Retain the original metadata and all
        // dense, PLE, MTP and already-Q4 tensors in the original two files.
        const bool compare_uniform = n_backbone == 2 && paths.size() == 3;
        int n_experts = 0, n_q6 = 0, n_q8 = 0;
''')
    text = insert_once(text, '                if (it != weights_map.end()) {', r'''
                if (compare_uniform && idx == 2) {
                    const bool routed = tensor_name.find(".ffn_gate_exps.") != std::string::npos ||
                                        tensor_name.find(".ffn_up_exps.") != std::string::npos ||
                                        tensor_name.find(".ffn_down_exps.") != std::string::npos;
                    if (!routed) continue;
                    if (it == weights_map.end() || cur->type != GGML_TYPE_Q4_K ||
                        !ggml_are_same_shape(cur, it->second.tensor)) {
                        throw std::runtime_error("invalid uniform expert: " + tensor_name);
                    }
                    ++n_experts;
                    switch (it->second.tensor->type) {
                        case GGML_TYPE_Q4_K: continue;
                        case GGML_TYPE_Q6_K: ++n_q6; break;
                        case GGML_TYPE_Q8_0: ++n_q8; break;
                        default: throw std::runtime_error("unexpected source type: " + tensor_name);
                    }
                    allow_override_tensor = true;
                }
''')
    if mixed:
        # Force every routed tensor through the overlay, including Q4_K.
        text = text.replace("cur->type != GGML_TYPE_Q4_K ||", "cur->type != it->second.tensor->type ||")
        text = text.replace("case GGML_TYPE_Q4_K: continue;", "case GGML_TYPE_Q4_K: break;")
    elif keep in ("down", "gate-up"):
        op = "!=" if keep == "down" else "=="
        text = insert_once(text, "                    allow_override_tensor = true;\n                }",
                           f'                    if (tensor_name.find(".ffn_down_exps.") {op} std::string::npos) continue;\n')
    elif keep:
        key = f'++n_{keep}; break;'
        assert text.count(key) == 1
        text = text.replace(key, f'++n_{keep}; continue;')
    return insert_once(text, '        if (n_skipped > 0) {', '''
        if (compare_uniform && (n_experts != 120 || n_q6 != 18 || n_q8 != 2)) {
            throw std::runtime_error("expected 18 Q6_K and 2 Q8_0 replacements among 120 tensors");
        }
''')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('llama', type=Path)
    parser.add_argument('out', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--mixed', action='store_true', help='use all 120 type-preserving v7 replacements')
    mode.add_argument('--keep', choices=['q6', 'q8', 'down', 'gate-up'],
                        help='leave one group of tensors unchanged for a sensitivity test')
    args = parser.parse_args()
    base = args.llama.resolve()
    build = base / 'build'
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = base / 'src/llama-model-loader.cpp'
    rewritten = out / src.name
    rewritten.write_text(loader(src.read_text(), args.keep, args.mixed))
    commands = sp.check_output(['ninja', '-C', build, '-t', 'commands', 'llama'], text=True).splitlines()
    compile_cmd = shlex.split(next(cmd for cmd in commands if cmd.endswith(' -c ' + str(src))))
    flags = [x for x in compile_cmd if x.startswith(('-D', '-I', '-std='))]
    cxx = [compile_cmd[0], '-O3', *flags, '-std=c++17']
    obj = out / 'loader.o'
    sp.run([*cxx, '-c', rewritten, '-o', obj], check=True, cwd=out)
    link = shlex.split(next(cmd for cmd in commands if '-soname,libllama.so.' in cmd))
    objects = [build / x for x in link if x.endswith('.o')]
    original = next(o for o in objects if o.name == 'llama-model-loader.cpp.o')
    objects[objects.index(original)] = obj
    libs = [build / x for x in link if x.startswith('bin/libggml') and '.so' in x]
    if not objects or not libs:
        raise ValueError("Missing llama or ggml link inputs")
    sp.run([*cxx, Path(__file__).resolve().with_name('compare.cpp'), *objects, *libs,
            '-pthread', f'-Wl,-rpath,{build / "bin"}', '-o', out / 'compare'], check=True, cwd=out)


if __name__ == '__main__':
    main()
