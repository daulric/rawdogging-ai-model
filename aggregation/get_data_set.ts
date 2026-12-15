import { readFileSync as readFile, writeFileSync as writeFile } from "node:fs"
import { resolve } from "node:path"

export function get_data_set_txt(file_p: string) {
    const file_path = resolve(process.cwd(), file_p);
    const content = readFile(file_path, "utf-8");
    return content
}

export function get_text_to_arr(content: string) {
    return content.split(/\r?\n/)
}

export function save_to_file(name: string, ext: string, content: any) {
    writeFile(`out/${name}.${ext}`, 'Hello, world!', 'utf8');
    console.log('File saved successfully!');
}