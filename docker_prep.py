raw = open("requirements.txt", "rb").read()
encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
lines = [l for l in raw.decode(encoding).splitlines()
         if l and not l.lower().startswith("pywin")]
open("linux.txt", "w").write("\n".join(lines))
open("torch.txt", "w").write("\n".join(l for l in lines if l.startswith("torch==")))